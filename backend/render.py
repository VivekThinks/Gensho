"""Erase the original text in each speech bubble and typeset the English instead.

Dialogue bubbles have flat backgrounds (that is what the dialogue filter checks),
so erasing is a matter of filling the text area with the bubble's own colour.
"""

import base64
import os
from functools import lru_cache
from io import BytesIO
from pathlib import Path

import numpy as np
from dotenv import load_dotenv
from PIL import Image, ImageDraw, ImageFont

try:  # OpenCV comes with PaddleOCR; without it we fall back to painting a box
    import cv2
except ImportError:  # pragma: no cover
    cv2 = None

# Load backend/.env here too: this module reads RENDER_DEBUG and FONT_PATH as soon
# as it is imported, which can happen before any other module has loaded the file
load_dotenv(Path(__file__).parent / ".env")

FONT_DIR = Path(__file__).parent / "fonts"

# First font that loads wins. Drop a .ttf or .otf into backend/fonts/ (a comic
# style font looks best) or set FONT_PATH in backend/.env to choose your own.
# RENDER_STYLE=manga (default): UPPERCASE, slanted, condensed bold lettering like
# published scanlations. RENDER_STYLE=plain: normal-case upright text.
RENDER_STYLE = os.getenv("RENDER_STYLE", "manga").lower()
MANGA = RENDER_STYLE == "manga"
SLANT = 0.18  # how far the top of each letter leans right (manga style)

MANGA_FONTS = [
    "bahnschrift.ttf",  # Windows 10+ (used in its Bold Condensed setting)
    "arialnbi.ttf",
    "arialnb.ttf",  # Arial Narrow Bold (comes with Office)
    "impact.ttf",
]

FONT_CANDIDATES = [
    os.getenv("FONT_PATH", ""),
    *(MANGA_FONTS if MANGA else []),
    *sorted(str(p) for p in FONT_DIR.glob("*.ttf")),
    *sorted(str(p) for p in FONT_DIR.glob("*.otf")),
    "comicbd.ttf",  # Comic Sans Bold (Windows)
    "comic.ttf",
    "arialbd.ttf",
    "arial.ttf",
    "DejaVuSans-Bold.ttf",
]

RENDER_DEBUG = os.getenv("RENDER_DEBUG", "0") == "1"

# How much of the strip next to the text must look like bubble (0-1) for the erase
# area to keep growing there, and how far a pixel may differ from the bubble colour.
# Lower RENDER_MIN_FLAT (e.g. 0.9) if the room found is too small on noisy scans.
RENDER_MIN_FLAT = float(os.getenv("RENDER_MIN_FLAT", "0.98"))
RENDER_TOLERANCE = int(os.getenv("RENDER_TOLERANCE", "40"))
MIN_FONT_SIZE = 10
LINE_SPACING = 1.15


@lru_cache(maxsize=64)
def _font(size: int) -> ImageFont.FreeTypeFont:
    for candidate in FONT_CANDIDATES:
        if not candidate:
            continue
        try:
            font = ImageFont.truetype(candidate, size)
        except OSError:
            continue
        if "bahnschrift" in candidate.lower():
            try:
                font.set_variation_by_name("Bold Condensed")
            except Exception:  # variable-font support missing: keep the default cut
                pass
        return font
    try:
        return ImageFont.load_default(size)
    except TypeError:  # very old Pillow
        return ImageFont.load_default()


def _draw_text(canvas, xy, text, font, fill, stroke_width, stroke_fill) -> None:
    """Draw one line of text, slanted in the manga style."""
    x, y = xy
    if not MANGA:
        ImageDraw.Draw(canvas).text(
            (x, y), text, font=font, fill=fill,
            stroke_width=stroke_width, stroke_fill=stroke_fill,
        )
        return
    left, top, right, bottom = font.getbbox(text, stroke_width=stroke_width)
    pad = stroke_width + 2
    h = bottom - top + 2 * pad
    w = right - left + 2 * pad + int(SLANT * h) + 2
    layer = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    ImageDraw.Draw(layer).text(
        (pad - left, pad - top), text, font=font, fill=fill,
        stroke_width=stroke_width, stroke_fill=stroke_fill,
    )
    layer = layer.transform(
        layer.size, Image.AFFINE, (1, SLANT, -SLANT * h, 0, 1, 0), resample=Image.BICUBIC
    )
    canvas.paste(layer, (int(x + left - pad), int(y + top - pad)), layer)


def _wrap(text: str, font, max_width: int) -> list[str]:
    """Break text into lines no wider than max_width (a long word may overflow)."""
    lines, current = [], ""
    for word in text.split():
        trial = f"{current} {word}".strip()
        if not current or font.getlength(trial) <= max_width:
            current = trial
        else:
            lines.append(current)
            current = word
    if current:
        lines.append(current)
    return lines


def _balanced_lines(text: str, font, max_width: int, n_lines: int) -> list[str]:
    """Split text into exactly n_lines lines of similar width.

    Greedy wrapping fills each line and leaves a short orphan at the end
    ("understand" / "this?"). Comic lettering uses evenly sized lines instead,
    so pick the split that minimises the sum of squared line widths.
    """
    words = text.split()
    if n_lines <= 1 or len(words) <= n_lines:
        return _wrap(text, font, max_width)

    space = font.getlength(" ")
    word_w = [font.getlength(w) for w in words]
    count = len(words)

    def width(i: int, j: int) -> float:  # words[i:j] on one line
        return sum(word_w[i:j]) + space * (j - i - 1)

    inf = float("inf")
    cost = [[inf] * (count + 1) for _ in range(n_lines + 1)]
    cut = [[0] * (count + 1) for _ in range(n_lines + 1)]
    cost[0][0] = 0.0
    for k in range(1, n_lines + 1):
        for j in range(k, count + 1):
            for i in range(k - 1, j):
                w = width(i, j)
                if w > max_width and j - i > 1:
                    continue
                total = cost[k - 1][i] + w * w
                if total < cost[k][j]:
                    cost[k][j], cut[k][j] = total, i

    if cost[n_lines][count] == inf:  # no valid split: fall back to greedy
        return _wrap(text, font, max_width)

    lines, j = [], count
    for k in range(n_lines, 0, -1):
        i = cut[k][j]
        lines.append(" ".join(words[i:j]))
        j = i
    return lines[::-1]


def _fit(text: str, width: int, height: int, max_size: int):
    """Pick the font size and line breaks that look most natural in width x height.

    "Largest size that fits" tends to produce tall, narrow, cramped blocks. So
    among sizes between 70% and 100% of max_size we prefer fewer lines: each
    layout is scored as size / sqrt(line count).
    """
    max_size = max(max_size, MIN_FONT_SIZE)
    floor = max(MIN_FONT_SIZE, int(max_size * 0.7))

    def layout(size: int):
        font = _font(size)
        lines = _wrap(text, font, width)
        line_height = int(size * LINE_SPACING)
        fits = len(lines) * line_height <= height and all(
            font.getlength(line) <= width for line in lines
        )
        return font, lines, line_height, fits

    best = None  # (score, font, lines, line_height)
    for size in range(max_size, floor - 1, -1):
        font, lines, line_height, fits = layout(size)
        if fits:
            score = size / (len(lines) ** 0.5)
            if best is None or score > best[0]:
                best = (score, font, lines, line_height)

    if best is None:  # nothing fit at 70-100%: shrink until it does
        for size in range(floor - 1, MIN_FONT_SIZE - 1, -1):
            font, lines, line_height, fits = layout(size)
            if fits:
                best = (0, font, lines, line_height)
                break

    if best is None:  # still nothing: use the smallest size anyway
        font, lines, line_height, _ = layout(MIN_FONT_SIZE)
        best = (0, font, lines, line_height)

    _, font, lines, line_height = best
    return font, _balanced_lines(text, font, width, len(lines)), line_height


def _ring_color(pixels: np.ndarray, rect: tuple[int, int, int, int], thickness: int = 5):
    """Median colour of a thin ring just outside rect (the bubble's own colour)."""
    h_img, w_img = pixels.shape[:2]
    x1, y1, x2, y2 = rect
    ox1, oy1 = max(x1 - thickness, 0), max(y1 - thickness, 0)
    ox2, oy2 = min(x2 + thickness, w_img), min(y2 + thickness, h_img)

    mask = np.ones((oy2 - oy1, ox2 - ox1), dtype=bool)
    mask[y1 - oy1 : y2 - oy1, x1 - ox1 : x2 - ox1] = False

    ring = pixels[oy1:oy2, ox1:ox2][mask]
    if ring.size == 0:
        return (255, 255, 255)
    return tuple(int(v) for v in np.median(ring, axis=0))


def _grow(
    pixels: np.ndarray,
    rect: tuple[int, int, int, int],
    fill: tuple[int, int, int],
    max_grow: int,
    step: int = 3,
    tolerance: int = 40,
    min_flat: float = 0.98,
):
    """Grow rect outward, one side at a time, while the strip just outside it is
    still the bubble's own colour. Stops at the bubble outline, so the result
    stays inside the bubble and gives the English as much room as possible.

    Returns (rect, grown, blocked): how far each side grew, and for each side the
    share of bubble-coloured pixels in the strip that stopped it (None if it only
    stopped at the size limit). Handy for debugging.
    """
    h_img, w_img = pixels.shape[:2]
    x1, y1, x2, y2 = rect
    fill_arr = np.array(fill, dtype=int)

    def strip_flatness(sx1: int, sy1: int, sx2: int, sy2: int) -> float:
        if sx1 < 0 or sy1 < 0 or sx2 > w_img or sy2 > h_img:
            return 0.0
        if sx2 <= sx1 or sy2 <= sy1:
            return 0.0
        strip = pixels[sy1:sy2, sx1:sx2].reshape(-1, 3).astype(int)
        close = np.abs(strip - fill_arr).max(axis=1) <= tolerance
        return float(close.mean())

    grown = {"left": 0, "right": 0, "top": 0, "bottom": 0}
    blocked: dict[str, float | None] = {side: None for side in grown}
    done = {side: False for side in grown}

    while not all(done.values()):
        for side in grown:
            if done[side]:
                continue
            if grown[side] >= max_grow:
                done[side] = True
                continue
            if side == "left":
                flat = strip_flatness(x1 - step, y1, x1, y2)
            elif side == "right":
                flat = strip_flatness(x2, y1, x2 + step, y2)
            elif side == "top":
                flat = strip_flatness(x1, y1 - step, x2, y1)
            else:
                flat = strip_flatness(x1, y2, x2, y2 + step)

            if flat < min_flat:
                done[side], blocked[side] = True, round(flat, 2)
                continue

            grown[side] += step
            if side == "left":
                x1 -= step
            elif side == "right":
                x2 += step
            elif side == "top":
                y1 -= step
            else:
                y2 += step

    # Pull each grown side back one step so we never paint over the outline itself
    if grown["left"]:
        x1 += step
    if grown["right"]:
        x2 -= step
    if grown["top"]:
        y1 += step
    if grown["bottom"]:
        y2 -= step
    return (x1, y1, x2, y2), grown, blocked


def _bubble_interior(pixels, base, fill, tolerance, grow):
    """Find the inside of the speech bubble around the text.

    Returns (mask, ox, oy) or None. mask is a boolean array for a window of the page
    that starts at (ox, oy); True means "inside the bubble, clear of its outline".
    It follows the real shape, so round and overlapping bubbles are handled too.
    """
    if cv2 is None:
        return None
    h_img, w_img = pixels.shape[:2]
    x1, y1, x2, y2 = base
    wx1, wy1 = max(x1 - grow, 0), max(y1 - grow, 0)
    wx2, wy2 = min(x2 + grow, w_img), min(y2 + grow, h_img)
    window = pixels[wy1:wy2, wx1:wx2]

    diff = np.abs(window.astype(int) - np.array(fill)).max(axis=2)
    flat = diff <= tolerance
    seed = np.zeros_like(flat)
    seed[y1 - wy1 : y2 - wy1, x1 - wx1 : x2 - wx1] = True  # the Korean text itself
    _, labels = cv2.connectedComponents((flat | seed).astype(np.uint8), connectivity=4)
    label = labels[(y1 + y2) // 2 - wy1, (x1 + x2) // 2 - wx1]
    if label == 0:
        return None
    inside = labels == label

    # Letters the OCR missed are "holes" in the bubble: count the small ones near the
    # text as inside too. A big enclosed shape (the bubble's own outline, when the whole
    # bubble fits in the window) must never count as "inside".
    n_holes, hole_labels, hole_stats, _ = cv2.connectedComponentsWithStats(
        (~inside).astype(np.uint8), connectivity=4
    )
    edge_ids = set(
        np.concatenate(
            [hole_labels[0], hole_labels[-1], hole_labels[:, 0], hole_labels[:, -1]]
        ).tolist()
    )
    base_area = max((x2 - x1) * (y2 - y1), 1)
    allow = np.zeros(n_holes, dtype=bool)
    for i in range(1, n_holes):
        hw, hh, harea = hole_stats[i][2], hole_stats[i][3], hole_stats[i][4]
        if i not in edge_ids and hw * hh <= 1.5 * base_area and harea <= base_area:
            allow[i] = True
    inside |= allow[hole_labels]

    # Stay a few pixels away from the outline
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    inside = cv2.erode(inside.astype(np.uint8), kernel).astype(bool)

    base_area = max((x2 - x1) * (y2 - y1), 1)
    if inside.sum() < base_area * 1.2:  # too small to be a real bubble: not usable
        return None
    return inside, wx1, wy1


def _row_runs(mask: np.ndarray, x: int):
    """For each row of mask, the (left, right) stretch of True around column x."""
    runs = []
    for row in mask:
        if not row[x]:
            runs.append(None)
            continue
        bad = np.flatnonzero(~row)
        left = bad[bad < x].max() + 1 if (bad < x).any() else 0
        right = bad[bad > x].min() if (bad > x).any() else len(row)
        runs.append((int(left), int(right)))
    return runs


def _split_to_widths(words, font, avail):
    """Split words into len(avail) lines, line i no wider than avail[i], filling each
    line in proportion to the room it has (so text takes the bubble's shape)."""
    n_lines, count = len(avail), len(words)
    if count < n_lines:
        return None
    space = font.getlength(" ")
    word_w = [font.getlength(w) for w in words]

    def width(i, j):
        return sum(word_w[i:j]) + space * (j - i - 1)

    inf = float("inf")
    cost = [[inf] * (count + 1) for _ in range(n_lines + 1)]
    cut = [[0] * (count + 1) for _ in range(n_lines + 1)]
    cost[0][0] = 0.0
    for k in range(1, n_lines + 1):
        for j in range(k, count + 1):
            for i in range(k - 1, j):
                w = width(i, j)
                if w > avail[k - 1] or cost[k - 1][i] == inf:
                    continue
                total = cost[k - 1][i] + (avail[k - 1] - w) ** 2
                if total < cost[k][j]:
                    cost[k][j], cut[k][j] = total, i
    if cost[n_lines][count] == inf:
        return None
    lines, j = [], count
    for k in range(n_lines, 0, -1):
        i = cut[k][j]
        lines.append(" ".join(words[i:j]))
        j = i
    return lines[::-1]


def _fit_in_shape(text, interior, cx, cy, max_size):
    """Lay the text out inside the bubble's real shape.

    Returns (font, [(line, left_x, top_y), ...], line_height) in page coordinates,
    or None if nothing fits (the caller then uses the simple rectangle layout).
    """
    mask, ox, oy = interior
    words = text.split()
    if not words:
        return None
    height = mask.shape[0]
    lx, ly = int(cx - ox), int(cy - oy)
    if not (0 <= lx < mask.shape[1]) or not mask[ly, lx]:
        # the text centre can sit on a letter-free gap; use the nearest inside pixel
        rows = np.flatnonzero(mask[:, lx]) if 0 <= lx < mask.shape[1] else []
        if len(rows) == 0:
            return None
        ly = int(rows[np.argmin(np.abs(rows - ly))])
    runs = _row_runs(mask, lx)

    max_size = max(max_size, MIN_FONT_SIZE)
    floor = max(MIN_FONT_SIZE, int(max_size * 0.7))
    best = None  # (score, font, placed, line_height)
    for size in range(max_size, floor - 1, -1):
        font = _font(size)
        line_height = int(size * LINE_SPACING)
        halo = max(2, int(size * 0.08)) + (int(size * SLANT) // 2 if MANGA else 0)
        for n in range(1, min(len(words), 6) + 1):
            top = ly - (n * line_height) // 2
            if top < 0 or top + n * line_height > height:
                continue
            spans, avail, ok = [], [], True
            for i in range(n):
                rows = runs[top + i * line_height : top + (i + 1) * line_height]
                if any(r is None for r in rows):
                    ok = False
                    break
                left = max(r[0] for r in rows)
                right = min(r[1] for r in rows)
                if right - left - 2 * halo < size:
                    ok = False
                    break
                spans.append((left, right))
                avail.append(right - left - 2 * halo)
            if not ok:
                continue
            lines = _split_to_widths(words, font, avail)
            if lines is None:
                continue
            score = size / (n**0.5)
            if best is None or score > best[0]:
                placed = []
                for i, line in enumerate(lines):
                    left, right = spans[i]
                    x = ox + (left + right) / 2 - font.getlength(line) / 2
                    placed.append((line, x, oy + top + i * line_height))
                best = (score, font, placed, line_height)
    if best is None:
        return None
    return best[1], best[2], best[3]


def _erase_text(
    canvas: Image.Image,
    pixels: np.ndarray,
    base: tuple[int, int, int, int],
    fill: tuple[int, int, int],
    ink_threshold: int = 40,
    interior=None,
    reach: int = 0,
    grow_pad: int = 0,
    any_blob: bool = False,
) -> None:
    """Remove the original lettering from canvas, leaving the artwork around it.

    Only the letter pixels are filled in (inpainting), so soft gradients and rays
    next to the text stay intact instead of being covered by a hard-edged box. With
    `interior` (the bubble's shape) it also cleans up faint or missed letters up to
    `reach` pixels around the text, so no ghost lettering shows through.
    """
    h_img, w_img = pixels.shape[:2]
    x1, y1, x2, y2 = base

    if cv2 is None:  # fallback: cover the area with the bubble colour
        ImageDraw.Draw(canvas).rectangle([x1, y1, x2, y2], fill=fill)
        return

    pad = max(8, int(grow_pad * (3.0 if any_blob else 1.6)) + 2)  # context around the text for the fill-in
    zx1, zy1 = x1, y1
    zx2, zy2 = x2, y2
    if interior is not None:
        zx1, zy1 = max(x1 - reach // 2, 0), max(y1 - reach, 0)
        zx2, zy2 = min(x2 + reach // 2, w_img), min(y2 + reach, h_img)
    cx1, cy1 = max(zx1 - pad, 0), max(zy1 - pad, 0)
    cx2, cy2 = min(zx2 + pad, w_img), min(zy2 + pad, h_img)
    region = pixels[cy1:cy2, cx1:cx2]

    # Where we may erase: the text box, plus (for real bubbles) the bubble's inside
    zone = np.zeros(region.shape[:2], dtype=np.uint8)
    zone[y1 - cy1 : y2 - cy1, x1 - cx1 : x2 - cx1] = 255
    if interior is not None:
        imask, ix, iy = interior
        sx1, sy1 = max(cx1, ix), max(cy1, iy)
        sx2, sy2 = min(cx2, ix + imask.shape[1]), min(cy2, iy + imask.shape[0])
        if sx2 > sx1 and sy2 > sy1:
            part = imask[sy1 - iy : sy2 - iy, sx1 - ix : sx2 - ix]
            zone[sy1 - cy1 : sy2 - cy1, sx1 - cx1 : sx2 - cx1] |= part.astype(np.uint8) * 255
            keep = np.zeros_like(zone)  # but only near the text, never the whole bubble
            keep[zy1 - cy1 : zy2 - cy1, zx1 - cx1 : zx2 - cx1] = 255
            zone = cv2.bitwise_and(zone, keep)

    # Letter pixels = pixels clearly different from the bubble colour
    diff = np.abs(region.astype(int) - np.array(fill)).max(axis=2)
    core = np.zeros(region.shape[:2], dtype=np.uint8)
    core[y1 - cy1 : y2 - cy1, x1 - cx1 : x2 - cx1] = 255
    # Inside the OCR box any difference from the bubble colour counts as lettering.
    # In the extra reach around it only high-contrast pixels do, so faint speed lines
    # and gradients next to the text are left alone instead of being smeared.
    mask = cv2.bitwise_or(
        cv2.bitwise_and((diff > ink_threshold).astype(np.uint8) * 255, core),
        cv2.bitwise_and((diff > max(ink_threshold, 90)).astype(np.uint8) * 255, zone),
    )

    if grow_pad > 0:
        # Letters often stick out past the OCR box (big or stylised lettering). Take
        # any ink blob that touches the text box and erase all of it, as long as it
        # stays inside the bubble (or, for captions, is not huge like a drawing).
        wide = np.zeros_like(zone)
        gx = int(grow_pad * (3.0 if any_blob else 1.6))  # letters missed by OCR are usually beside the text
        wx1, wy1 = max(x1 - gx - cx1, 0), max(y1 - grow_pad - cy1, 0)
        wx2 = min(x2 + gx - cx1, region.shape[1])
        wy2 = min(y2 + grow_pad - cy1, region.shape[0])
        wide[wy1:wy2, wx1:wx2] = 255
        if interior is not None:
            allowed = zone.copy()
            imask, ix, iy = interior
            sx1, sy1 = max(cx1, ix), max(cy1, iy)
            sx2, sy2 = min(cx2, ix + imask.shape[1]), min(cy2, iy + imask.shape[0])
            if sx2 > sx1 and sy2 > sy1:
                part = imask[sy1 - iy : sy2 - iy, sx1 - ix : sx2 - ix]
                allowed[sy1 - cy1 : sy2 - cy1, sx1 - cx1 : sx2 - cx1] |= part.astype(np.uint8) * 255
            wide = cv2.bitwise_and(wide, allowed)
        # Real letters are high contrast; faint speed lines and gradients are not
        ink_all = (diff > max(ink_threshold, 80)).astype(np.uint8) * 255
        # Caption on a plain background: judge whole blobs, so a letter is erased
        # completely or not at all (never half of it)
        ink = ink_all if any_blob else cv2.bitwise_and(ink_all, wide)
        n, labels, stats, _ = cv2.connectedComponentsWithStats(ink, connectivity=8)
        box_area = max((x2 - x1) * (y2 - y1), 1)
        bx1, by1, bx2, by2 = x1 - cx1, y1 - cy1, x2 - cx1, y2 - cy1
        for i in range(1, n):
            lx, ly, lw, lh, area = stats[i]
            touches = lx < bx2 and lx + lw > bx1 and ly < by2 and ly + lh > by1
            if any_blob:
                mx, my = lx + lw / 2, ly + lh / 2
                inside = wx1 <= mx <= wx2 and wy1 <= my <= wy2
                edge = lx <= 0 or ly <= 0 or lx + lw >= region.shape[1] or ly + lh >= region.shape[0]
                if inside and not edge and area <= box_area * 3:
                    mask[labels == i] = 255
            elif touches and area <= box_area * 3:
                mask[labels == i] = 255

    mask = cv2.dilate(mask, np.ones((3, 3), np.uint8), iterations=2)  # soft glyph edges
    if grow_pad == 0:
        mask = cv2.bitwise_and(mask, cv2.dilate(zone, np.ones((3, 3), np.uint8)))

    bgr = np.ascontiguousarray(region[:, :, ::-1])
    filled = cv2.inpaint(bgr, mask, 3, cv2.INPAINT_TELEA)
    rgb = np.ascontiguousarray(filled[:, :, ::-1])
    # Copy back only the erased pixels. Pasting the whole crop would wipe English that
    # a neighbouring bubble already drew inside the same area.
    current = np.array(canvas.crop((cx1, cy1, cx2, cy2)).convert("RGB"))
    changed = cv2.dilate(mask, np.ones((3, 3), np.uint8)) > 0
    current[changed] = rgb[changed]
    canvas.paste(Image.fromarray(current), (cx1, cy1))


def _ring_flatness(pixels, rect, ring, thickness: int = 6) -> float:
    """Share of the pixels just outside rect that match the surrounding colour."""
    h_img, w_img = pixels.shape[:2]
    x1, y1, x2, y2 = rect
    ox1, oy1 = max(x1 - thickness, 0), max(y1 - thickness, 0)
    ox2, oy2 = min(x2 + thickness, w_img), min(y2 + thickness, h_img)
    mask = np.ones((oy2 - oy1, ox2 - ox1), dtype=bool)
    mask[y1 - oy1 : y2 - oy1, x1 - ox1 : x2 - ox1] = False
    vals = pixels[oy1:oy2, ox1:ox2][mask].astype(int)
    if len(vals) == 0:
        return 0.0
    return float((np.abs(vals - np.array(ring)).max(axis=1) <= 30).mean())


def _is_open_area(mask: np.ndarray) -> bool:
    """True if the flat area around the text runs off the edge on most sides, i.e.
    there is no bubble outline around it."""
    sides = [mask[0].mean(), mask[-1].mean(), mask[:, 0].mean(), mask[:, -1].mean()]
    return sum(s > 0.3 for s in sides) >= 2


def _render_art_text(canvas, draw, pixels, bubble, text) -> bool:
    """Re-letter a caption that sits on artwork rather than in a bubble.

    The Korean letters are inpainted away, then the English is drawn with a thick
    contrasting outline so it stays readable over any picture.
    """
    h_img, w_img = pixels.shape[:2]
    x1, y1, x2, y2 = bubble["box"]
    line_h = (y2 - y1) / max(bubble.get("line_count", 1), 1)

    if not any(ch.isalnum() for ch in text):
        return True  # "?!" and the like are universal: leave the original drawing alone
    korean_chars = sum("\uac00" <= ch <= "\ud7a3" for ch in bubble.get("text", ""))
    if line_h > 170 and korean_chars <= 3:
        return True  # giant one-to-three syllable lettering is a sound effect: leave it

    ring = _ring_color(pixels, (x1, y1, x2, y2))
    flat_ring = _ring_flatness(pixels, (x1, y1, x2, y2), ring) >= 0.9
    if not flat_ring:
        korean = sum("\uac00" <= ch <= "\ud7a3" for ch in bubble.get("text", ""))
        if korean <= 2:
            return True  # one or two syllables over busy art: a sound effect, leave it
        return False  # real words over art, e.g. an irregular speech bubble: use bubble path
    pad = 4
    box = (max(x1 - pad, 0), max(y1 - pad, 0), min(x2 + pad, w_img), min(y2 + pad, h_img))
    _erase_text(
        canvas, pixels, box, ring, ink_threshold=40, grow_pad=int(line_h * 0.7), any_blob=flat_ring
    )

    # Text colour follows the lettering that was there (captions are light-on-dark or
    # dark-on-light), falling back to the surroundings
    region = pixels[y1:y2, x1:x2].reshape(-1, 3).astype(int)
    ring_lum = 0.299 * ring[0] + 0.587 * ring[1] + 0.114 * ring[2]
    lum = region @ np.array([0.299, 0.587, 0.114])
    far = region[np.argsort(np.abs(lum - ring_lum))[-max(len(lum) // 8, 1):]]
    ink_src = tuple(int(v) for v in far.mean(axis=0)) if len(far) else (255, 255, 255)
    ink_lum = 0.299 * ink_src[0] + 0.587 * ink_src[1] + 0.114 * ink_src[2]
    ink = (250, 250, 250) if ink_lum > 128 else (15, 15, 15)
    outline = (15, 15, 15) if ink_lum > 128 else (250, 250, 250)

    # Stay within the width of the original lettering, so two captions side by side
    # never run into each other; use extra lines if the English is longer
    width = max(int((x2 - x1) * 1.0), 60)
    font, lines, lh = _fit(text, width, int((y2 - y1) * 2.4) + 20, int(line_h * 0.95))
    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
    top = cy - len(lines) * lh / 2
    stroke = max(2, int(font.size * 0.14))
    for i, line in enumerate(lines):
        left = min(max(cx - font.getlength(line) / 2, 2), w_img - font.getlength(line) - 2)
        _draw_text(canvas, (left, top + i * lh), line, font, ink, stroke, outline)
    return True


def render_translations(image: Image.Image, bubbles: list[dict]) -> Image.Image:
    """Return a copy of the page with each translated bubble re-lettered in English."""
    canvas = image.convert("RGB")
    pixels = np.array(canvas)  # read colours from the untouched original
    draw = ImageDraw.Draw(canvas)
    h_img, w_img = pixels.shape[:2]

    for bubble in bubbles:
        text = (bubble.get("translation") or "").strip()
        if not text:
            continue
        if MANGA:
            text = text.upper()

        x1, y1, x2, y2 = bubble["box"]
        height = y2 - y1
        line_height_px = height / max(bubble.get("line_count", 1), 1)

        if bubble.get("art") and _render_art_text(canvas, draw, pixels, bubble, text):
            continue  # caption on the artwork (or a sound effect left alone)

        # Colour of the bubble, sampled just outside the original text
        fill = _ring_color(pixels, (x1, y1, x2, y2))

        # Cover the Korean (a small margin catches anti-aliased edges), then grow
        # outward into the empty part of the bubble to make room for the English
        margin = max(3, int(line_height_px * 0.25))
        base = (
            max(x1 - margin, 0),
            max(y1 - margin, 0),
            min(x2 + margin, w_img),
            min(y2 + margin, h_img),
        )
        (rx1, ry1, rx2, ry2), grown, blocked = _grow(
            pixels,
            base,
            fill,
            int(line_height_px * 2.5),
            tolerance=RENDER_TOLERANCE,
            min_flat=RENDER_MIN_FLAT,
        )
        soft = 3  # a few pixels beyond the OCR box catch soft glyph edges
        interior = _bubble_interior(
            pixels, base, fill, RENDER_TOLERANCE, int(line_height_px * 2.5) + margin
        )
        wide_look = _bubble_interior(
            pixels, base, fill, RENDER_TOLERANCE, max(int(line_height_px * 6), 120)
        )
        if wide_look is not None and _is_open_area(wide_look[0]):
            # Not enclosed by a bubble outline: it is big lettering on the page
            # background (a caption), so treat it like text on the artwork
            if _render_art_text(canvas, draw, pixels, bubble, text):
                continue
        _erase_text(
            canvas,
            pixels,
            (
                max(x1 - soft, 0),
                max(y1 - soft, 0),
                min(x2 + soft, w_img),
                min(y2 + soft, h_img),
            ),
            fill,
            interior=interior,
            reach=int(line_height_px),
            grow_pad=int(line_height_px * 0.6) if interior is not None else 0,
        )

        # Keep a little air around the lettering. English is capped at the height of
        # the original lettering, which keeps the line count (and block shape) natural
        placed = None
        if interior is not None:
            placed = _fit_in_shape(
                text, interior, (x1 + x2) / 2, (y1 + y2) / 2, int(line_height_px * 1.0)
            )
        if placed is not None:
            font, positions, line_height = placed
        else:  # no usable bubble shape: fit into the simple grown rectangle
            inner = 4
            font, lines, line_height = _fit(
                text,
                (rx2 - rx1) - 2 * inner,
                int(((ry2 - ry1) - 2 * inner) * 0.9),  # leave breathing room
                int(line_height_px * 1.0),
            )
            top = ry1 + ((ry2 - ry1) - len(lines) * line_height) / 2
            positions = [
                (line, rx1 + ((rx2 - rx1) - font.getlength(line)) / 2, top + i * line_height)
                for i, line in enumerate(lines)
            ]
        lines = [p[0] for p in positions]

        luminance = 0.299 * fill[0] + 0.587 * fill[1] + 0.114 * fill[2]
        ink = (20, 20, 20) if luminance > 128 else (245, 245, 245)

        halo = max(2, int(font.size * 0.08))
        for line, left, top_y in positions:
            _draw_text(canvas, (left, top_y), line, font, ink, halo, fill)

        if RENDER_DEBUG:
            draw.rectangle(base, outline=(0, 90, 255), width=2)  # blue: Korean + margin
            draw.rectangle([rx1, ry1, rx2, ry2], outline=(255, 0, 0), width=2)  # red: room
            print(
                f"[render] bubble {bubble.get('id')}: image {w_img}x{h_img}, "
                f"korean box {bubble['box']} fill {fill}\n"
                f"         blue (korean+margin) {base[2] - base[0]}x{base[3] - base[1]}px -> "
                f"red (room) {rx2 - rx1}x{ry2 - ry1}px, font {font.size}px, {len(lines)} lines\n"
                f"         grew {grown}\n"
                f"         blocked by bubble-colour share {blocked} (needs {RENDER_MIN_FLAT})"
            )

    return canvas


def to_data_url(image: Image.Image) -> str:
    """Encode as a JPEG data URL the frontend can show directly in an <img>."""
    buffer = BytesIO()
    image.save(buffer, format="JPEG", quality=92)
    return "data:image/jpeg;base64," + base64.b64encode(buffer.getvalue()).decode()
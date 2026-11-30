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
FONT_CANDIDATES = [
    os.getenv("FONT_PATH", ""),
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
            return ImageFont.truetype(candidate, size)
        except OSError:
            continue
    try:
        return ImageFont.load_default(size)
    except TypeError:  # very old Pillow
        return ImageFont.load_default()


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


def _erase_text(
    canvas: Image.Image,
    pixels: np.ndarray,
    base: tuple[int, int, int, int],
    fill: tuple[int, int, int],
    ink_threshold: int = 70,
) -> None:
    """Remove the original lettering from canvas, leaving the artwork around it.

    Only the letter pixels are filled in (inpainting), so soft gradients and rays
    next to the text stay intact instead of being covered by a hard-edged box.
    """
    h_img, w_img = pixels.shape[:2]
    x1, y1, x2, y2 = base

    if cv2 is None:  # fallback: cover the area with the bubble colour
        ImageDraw.Draw(canvas).rectangle([x1, y1, x2, y2], fill=fill)
        return

    pad = 8  # a little context around the text for the fill-in
    cx1, cy1 = max(x1 - pad, 0), max(y1 - pad, 0)
    cx2, cy2 = min(x2 + pad, w_img), min(y2 + pad, h_img)
    region = pixels[cy1:cy2, cx1:cx2]

    # Letter pixels = pixels clearly different from the bubble colour, inside base
    diff = np.abs(region.astype(int) - np.array(fill)).max(axis=2)
    mask = (diff > ink_threshold).astype(np.uint8) * 255
    inside = np.zeros_like(mask)
    inside[y1 - cy1 : y2 - cy1, x1 - cx1 : x2 - cx1] = 255
    mask = cv2.bitwise_and(mask, inside)
    mask = cv2.dilate(mask, np.ones((3, 3), np.uint8))  # also cover soft glyph edges

    bgr = np.ascontiguousarray(region[:, :, ::-1])
    filled = cv2.inpaint(bgr, mask, 3, cv2.INPAINT_TELEA)
    rgb = np.ascontiguousarray(filled[:, :, ::-1])
    canvas.paste(Image.fromarray(rgb), (cx1, cy1))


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

        x1, y1, x2, y2 = bubble["box"]
        height = y2 - y1
        line_height_px = height / max(bubble.get("line_count", 1), 1)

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
        )

        # Keep a little air around the lettering. English is capped at the height of
        # the original lettering, which keeps the line count (and block shape) natural
        inner = 4
        font, lines, line_height = _fit(
            text,
            (rx2 - rx1) - 2 * inner,
            int(((ry2 - ry1) - 2 * inner) * 0.9),  # leave breathing room
            int(line_height_px * 1.0),
        )

        luminance = 0.299 * fill[0] + 0.587 * fill[1] + 0.114 * fill[2]
        ink = (20, 20, 20) if luminance > 128 else (245, 245, 245)

        halo = max(2, int(font.size * 0.08))
        top = ry1 + ((ry2 - ry1) - len(lines) * line_height) / 2
        for i, line in enumerate(lines):
            left = rx1 + ((rx2 - rx1) - font.getlength(line)) / 2
            draw.text(
                (left, top + i * line_height),
                line,
                font=font,
                fill=ink,
                stroke_width=halo,  # soft outline in the bubble colour keeps it legible
                stroke_fill=fill,
            )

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
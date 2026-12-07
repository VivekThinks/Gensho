"""Filter and group OCR text lines into speech bubbles.

1. Dialogue filter: text inside a speech bubble or narration box sits on a flat
   background. Sound effects are drawn on busy artwork. We measure how flat the
   pixels around each line are and drop the busy ones.
2. Grouping: OCR returns one box per line of text. Lines that belong to the same
   bubble are stacked closely and overlap horizontally, so we merge those.
"""

import numpy as np


def hangul_count(text: str) -> int:
    return sum("\uac00" <= ch <= "\ud7a3" for ch in text)


def is_sound_effect(det: dict) -> bool:
    """Big one-to-three syllable lettering (콰, 앙, 후웅, 억...) is a sound effect.

    Real speech and captions are set much smaller (a line is rarely over ~90px tall). Sound effects must never be
    grouped with nearby dialogue, translated, or painted over.
    """
    x1, y1, x2, y2 = det["box"]
    height, width = y2 - y1, x2 - x1
    chars = hangul_count(det["text"])
    if chars == 0:
        return False
    # Big captions reach ~130px tall on a 690px-wide page; sound effects measured
    # 260-420px. Judge by height so wide captions are never caught.
    return height >= 170 and chars <= 3


def background_flatness(gray: np.ndarray, box: list[int]) -> float:
    """How flat is the background around a text box? 1.0 = perfectly flat.

    Looks at a thin ring of pixels around the box (not the text itself) and
    returns the fraction of them that are close to the ring's median shade.
    """
    h_img, w_img = gray.shape
    x1, y1, x2, y2 = box
    margin = max(4, int(0.3 * (y2 - y1)))

    ox1, oy1 = max(x1 - margin, 0), max(y1 - margin, 0)
    ox2, oy2 = min(x2 + margin, w_img), min(y2 + margin, h_img)

    # Outer rectangle minus the text box = ring
    mask = np.ones((oy2 - oy1, ox2 - ox1), dtype=bool)
    ix1, iy1 = max(x1, 0) - ox1, max(y1, 0) - oy1
    ix2, iy2 = min(x2, w_img) - ox1, min(y2, h_img) - oy1
    mask[iy1:iy2, ix1:ix2] = False

    ring = gray[oy1:oy2, ox1:ox2][mask]
    if ring.size == 0:
        return 0.0

    median = np.median(ring)
    return float(np.mean(np.abs(ring.astype(int) - median) <= 30))


def _vertical_gap(a: list[int], b: list[int]) -> int:
    """Pixels between two boxes vertically (negative if they overlap)."""
    return max(a[1], b[1]) - min(a[3], b[3])


def _horizontal_overlap_ratio(a: list[int], b: list[int]) -> float:
    """Shared width as a fraction of the narrower box (0 = no overlap)."""
    overlap = min(a[2], b[2]) - max(a[0], b[0])
    narrower = min(a[2] - a[0], b[2] - b[0])
    if narrower <= 0:
        return 0.0
    return max(overlap, 0) / narrower


def should_merge(
    a: list[int],
    b: list[int],
    gap_factor: float = 0.8,
    min_overlap: float = 0.3,
) -> bool:
    """True if two line boxes look like they belong to the same bubble."""
    line_height = min(a[3] - a[1], b[3] - b[1])
    close_vertically = _vertical_gap(a, b) <= gap_factor * line_height
    aligned = _horizontal_overlap_ratio(a, b) >= min_overlap
    return close_vertically and aligned


def group_into_bubbles(detections: list[dict]) -> list[dict]:
    """Turn a list of OCR lines into a list of bubbles in reading order."""
    n = len(detections)
    parent = list(range(n))

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    def union(i: int, j: int) -> None:
        parent[find(i)] = find(j)

    for i in range(n):
        for j in range(i + 1, n):
            if should_merge(detections[i]["box"], detections[j]["box"]):
                union(i, j)

    groups: dict[int, list[dict]] = {}
    for i, det in enumerate(detections):
        groups.setdefault(find(i), []).append(det)

    bubbles = []
    for lines in groups.values():
        lines.sort(key=lambda d: (d["box"][1], d["box"][0]))
        boxes = [d["box"] for d in lines]
        bubbles.append(
            {
                "text": " ".join(d["text"] for d in lines),
                "confidence": round(min(d["confidence"] for d in lines), 4),
                "box": [
                    min(b[0] for b in boxes),
                    min(b[1] for b in boxes),
                    max(b[2] for b in boxes),
                    max(b[3] for b in boxes),
                ],
                "line_count": len(lines),
            }
        )

    # Reading order: top to bottom, then left to right
    bubbles.sort(key=lambda b: (b["box"][1], b["box"][0]))
    for index, bubble in enumerate(bubbles, start=1):
        bubble["id"] = index
    return bubbles


def merge_row_fragments(bubbles: list[dict], gray: np.ndarray) -> list[dict]:
    """Join pieces of one caption that the OCR split apart on the same row.

    Big stylised captions on a plain page are often read as two boxes with a letter
    or two missed in between. If two boxes share a row, sit close together, and the
    page around the pair is plain (no bubble outline between them), they are one
    sentence: merge them so it is translated as one and the gap is erased with it.
    """
    items = [dict(b) for b in bubbles]
    merged = True
    while merged:
        merged = False
        for i in range(len(items)):
            for j in range(i + 1, len(items)):
                a, b = items[i], items[j]
                ba, bb = a["box"], b["box"]
                height = min(ba[3] - ba[1], bb[3] - bb[1])
                row_overlap = min(ba[3], bb[3]) - max(ba[1], bb[1])
                if row_overlap < 0.6 * height:
                    continue
                gap = max(ba[0], bb[0]) - min(ba[2], bb[2])
                line_h = max(
                    (ba[3] - ba[1]) / max(a.get("line_count", 1), 1),
                    (bb[3] - bb[1]) / max(b.get("line_count", 1), 1),
                )
                if gap > 3.0 * line_h or line_h < 40:  # small text is normal dialogue
                    continue
                h_a, h_b = ba[3] - ba[1], bb[3] - bb[1]
                if min(h_a, h_b) < 0.6 * max(h_a, h_b):  # different type sizes: not one caption
                    continue
                box = [
                    min(ba[0], bb[0]), min(ba[1], bb[1]),
                    max(ba[2], bb[2]), max(ba[3], bb[3]),
                ]
                # words of one line sitting right next to each other need less proof
                needed = 0.75 if gap <= 1.0 * line_h else 0.9
                if background_flatness(gray, box) < needed:
                    continue
                left, right = (a, b) if ba[0] <= bb[0] else (b, a)
                items[i] = {
                    "text": f"{left['text']} {right['text']}",
                    "confidence": min(a["confidence"], b["confidence"]),
                    "box": box,
                    "line_count": max(a.get("line_count", 1), b.get("line_count", 1)),
                }
                del items[j]
                merged = True
                break
            if merged:
                break
    items.sort(key=lambda d: (d["box"][1], d["box"][0]))
    for index, item in enumerate(items, start=1):
        item["id"] = index
    return items
"""Filter and group OCR text lines into speech bubbles.

1. Dialogue filter: text inside a speech bubble or narration box sits on a flat
   background. Sound effects are drawn on busy artwork. We measure how flat the
   pixels around each line are and drop the busy ones.
2. Grouping: OCR returns one box per line of text. Lines that belong to the same
   bubble are stacked closely and overlap horizontally, so we merge those.
"""

import numpy as np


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
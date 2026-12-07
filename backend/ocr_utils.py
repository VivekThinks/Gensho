"""Helpers that make OCR faster on large images."""

from PIL import Image


def shrink_for_ocr(image: Image.Image, max_width: int) -> tuple[Image.Image, float]:
    """Return (image, factor). Images wider than max_width are shrunk to that width.

    OCR time grows with pixel count, and text on a 3000 px wide page is read just as
    well at 1000 px. factor is new_width / old_width (1.0 means unchanged).
    """
    if max_width <= 0 or image.width <= max_width:
        return image, 1.0
    factor = max_width / image.width
    new_size = (max_width, max(1, round(image.height * factor)))
    return image.resize(new_size, Image.LANCZOS), factor


def scale_box(box: list[int], factor: float, width: int, height: int) -> list[int]:
    """Map a box found on the shrunken image back to the original image's pixels."""
    if factor == 1.0:
        return box
    x1, y1, x2, y2 = [v / factor for v in box]
    return [
        max(0, min(width, round(x1))),
        max(0, min(height, round(y1))),
        max(0, min(width, round(x2))),
        max(0, min(height, round(y2))),
    ]
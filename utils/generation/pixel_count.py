"""Total pixel count width*height."""

from __future__ import annotations

from PIL import Image


def pixel_count(image: Image.Image) -> int:
    w, h = image.size
    return int(w) * int(h)

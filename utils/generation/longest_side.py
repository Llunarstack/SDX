"""Return max(width, height)."""

from __future__ import annotations

from PIL import Image


def longest_side(image: Image.Image) -> int:
    w, h = image.size
    return max(int(w), int(h))

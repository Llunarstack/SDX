"""Return min(width, height)."""

from __future__ import annotations

from PIL import Image


def shortest_side(image: Image.Image) -> int:
    w, h = image.size
    return min(int(w), int(h))

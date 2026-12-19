"""Smallest square that can contain the image (size only)."""

from __future__ import annotations

from PIL import Image


def bounding_square(image: Image.Image) -> int:
    w, h = image.size
    return max(int(w), int(h))

"""True if two images have the same size."""

from __future__ import annotations

from PIL import Image


def same_size_img(a: Image.Image, b: Image.Image) -> bool:
    return a.size == b.size

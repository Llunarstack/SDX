"""True if width > height."""

from __future__ import annotations

from PIL import Image


def is_landscape(image: Image.Image) -> bool:
    w, h = image.size
    return w > h

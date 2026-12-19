"""True if height > width."""

from __future__ import annotations

from PIL import Image


def is_portrait(image: Image.Image) -> bool:
    w, h = image.size
    return h > w

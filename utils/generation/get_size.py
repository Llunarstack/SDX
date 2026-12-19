"""Return (width, height) of an image."""

from __future__ import annotations

from PIL import Image


def get_size(image: Image.Image) -> tuple[int, int]:
    return image.size

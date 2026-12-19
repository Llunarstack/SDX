"""Defensive image copy."""

from __future__ import annotations

from PIL import Image


def copy_image(image: Image.Image) -> Image.Image:
    return image.copy()

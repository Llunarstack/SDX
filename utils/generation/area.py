"""Alias for pixel_count."""

from __future__ import annotations

from PIL import Image

from utils.generation.pixel_count import pixel_count


def area(image: Image.Image) -> int:
    return pixel_count(image)

"""Image size in megapixels."""

from __future__ import annotations

from PIL import Image

from utils.generation.pixel_count import pixel_count


def megapixels(image: Image.Image) -> float:
    return pixel_count(image) / 1_000_000.0

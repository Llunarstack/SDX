"""Drop alpha and return RGB (white background)."""

from __future__ import annotations

from PIL import Image

from utils.generation.ensure_rgb import ensure_rgb


def strip_alpha(image: Image.Image) -> Image.Image:
    return ensure_rgb(image, bg=(255, 255, 255))

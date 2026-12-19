"""1 - brightness (normalized mean luma)."""

from __future__ import annotations

from PIL import Image

from utils.generation.brightness_luma import brightness_luma


def darkness_luma(image: Image.Image) -> float:
    return 1.0 - brightness_luma(image)

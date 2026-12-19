"""Mean luma normalized to [0,1]."""

from __future__ import annotations

from PIL import Image

from utils.generation.mean_luma import mean_luma


def brightness_luma(image: Image.Image) -> float:
    return mean_luma(image) / 255.0

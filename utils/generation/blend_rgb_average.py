"""Average blend alias for mean blend."""

from __future__ import annotations

from PIL import Image

from utils.generation.blend_rgb_mean import blend_rgb_mean


def blend_rgb_average(a: Image.Image, b: Image.Image) -> Image.Image:
    return blend_rgb_mean(a, b)

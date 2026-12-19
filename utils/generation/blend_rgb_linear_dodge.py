"""Linear dodge (add) blend."""

from __future__ import annotations

from PIL import Image

from utils.generation.blend_rgb_add import blend_rgb_add


def blend_rgb_linear_dodge(a: Image.Image, b: Image.Image) -> Image.Image:
    return blend_rgb_add(a, b)

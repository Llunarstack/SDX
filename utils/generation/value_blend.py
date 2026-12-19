"""Value blend alias of luminosity blend (HSV value ≈ luma proxy)."""

from __future__ import annotations

from PIL import Image

from utils.generation.luminosity_blend import luminosity_blend


def value_blend(base: Image.Image, overlay: Image.Image) -> Image.Image:
    return luminosity_blend(base, overlay)

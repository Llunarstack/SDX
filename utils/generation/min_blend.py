"""Per-channel minimum blend (alias of darken)."""

from __future__ import annotations

from PIL import Image

from utils.generation.darken_blend import darken_blend


def min_blend(base: Image.Image, overlay: Image.Image) -> Image.Image:
    return darken_blend(base, overlay)

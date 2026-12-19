"""Per-channel maximum blend (alias of lighten)."""

from __future__ import annotations

from PIL import Image

from utils.generation.lighten_blend import lighten_blend


def max_blend(base: Image.Image, overlay: Image.Image) -> Image.Image:
    return lighten_blend(base, overlay)

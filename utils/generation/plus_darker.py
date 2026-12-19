"""Plus darker: base + overlay - 1 (same as linear burn)."""

from __future__ import annotations

from PIL import Image

from utils.generation.linear_burn import linear_burn


def plus_darker(base: Image.Image, overlay: Image.Image) -> Image.Image:
    return linear_burn(base, overlay)

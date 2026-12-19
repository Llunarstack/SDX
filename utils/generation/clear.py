"""Alias for clear_blend."""

from __future__ import annotations

from PIL import Image

from utils.generation.clear_blend import clear_blend


def clear(base: Image.Image, overlay: Image.Image | None = None) -> Image.Image:
    return clear_blend(base, overlay)

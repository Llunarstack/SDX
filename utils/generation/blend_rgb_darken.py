"""Darken blend (per-channel min)."""

from __future__ import annotations

from PIL import Image

from utils.generation.blend_rgb_min import blend_rgb_min


def blend_rgb_darken(a: Image.Image, b: Image.Image) -> Image.Image:
    return blend_rgb_min(a, b)

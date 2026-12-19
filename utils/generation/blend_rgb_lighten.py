"""Lighten blend (per-channel max)."""

from __future__ import annotations

from PIL import Image

from utils.generation.blend_rgb_max import blend_rgb_max


def blend_rgb_lighten(a: Image.Image, b: Image.Image) -> Image.Image:
    return blend_rgb_max(a, b)

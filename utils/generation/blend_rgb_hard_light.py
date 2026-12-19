"""Hard-light blend (overlay with swapped args)."""

from __future__ import annotations

from PIL import Image

from utils.generation.blend_rgb_overlay import blend_rgb_overlay


def blend_rgb_hard_light(a: Image.Image, b: Image.Image) -> Image.Image:
    return blend_rgb_overlay(b, a)

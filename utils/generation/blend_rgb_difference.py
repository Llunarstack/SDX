"""Difference blend alias for abs diff."""

from __future__ import annotations

from PIL import Image

from utils.generation.blend_rgb_diff import blend_rgb_diff


def blend_rgb_difference(a: Image.Image, b: Image.Image) -> Image.Image:
    return blend_rgb_diff(a, b)

"""Nearest-neighbor resize for pixel art / mosaic workflows."""

from __future__ import annotations

from PIL import Image


def nearest_resize(image: Image.Image, size: tuple[int, int]) -> Image.Image:
    return image.convert("RGB").resize(size, Image.Resampling.NEAREST)

"""Solid-color canvas factory."""

from __future__ import annotations

from PIL import Image


def solid(size: tuple[int, int], color: tuple[int, int, int] = (0, 0, 0)) -> Image.Image:
    return Image.new("RGB", size, color)

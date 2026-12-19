"""Reduce color count via Pillow adaptive palette."""

from __future__ import annotations

from PIL import Image


def quantize_colors(img: Image.Image, *, colors: int = 16, dither: bool = False) -> Image.Image:
    if colors < 2:
        raise ValueError("colors must be >= 2")
    method = Image.Dither.FLOYDSTEINBERG if dither else Image.Dither.NONE
    return img.convert("RGB").quantize(colors=colors, dither=method).convert("RGB")

"""Median filter denoise for finishing / immune recovery."""

from __future__ import annotations

from PIL import Image, ImageFilter


def median_denoise(image: Image.Image, *, size: int = 3) -> Image.Image:
    size = max(3, int(size) | 1)  # odd
    return image.convert("RGB").filter(ImageFilter.MedianFilter(size=size))

"""3x3 sharpen convolution kernel."""

from __future__ import annotations

from PIL import Image, ImageFilter


def sharpen_kernel(image: Image.Image, *, passes: int = 1) -> Image.Image:
    img = image.convert("RGB")
    n = max(1, int(passes))
    for _ in range(n):
        img = img.filter(ImageFilter.SHARPEN)
    return img

"""Genesis wave 50: median denoise."""

from __future__ import annotations

from PIL import Image
from utils.generation.median_denoise import median_denoise


def test_median():
    img = Image.new("RGB", (16, 16), (100, 100, 100))
    img.putpixel((8, 8), (255, 0, 0))
    out = median_denoise(img, size=3)
    assert out.size == img.size

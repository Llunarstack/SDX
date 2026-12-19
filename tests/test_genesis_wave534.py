"""Genesis wave 534: pixel_sort."""

from __future__ import annotations

from PIL import Image
from utils.generation.pixel_sort import pixel_sort


def test_pixel_sort():
    img = Image.new("RGB", (16, 8), (50, 50, 50))
    for x in range(16):
        img.putpixel((x, 3), (200 - x * 5, 200 - x * 5, 200 - x * 5))
    out = pixel_sort(img, threshold=80)
    assert out.size == img.size

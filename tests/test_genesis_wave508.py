"""Genesis wave 508: cartoonize."""

from __future__ import annotations

from PIL import Image
from utils.generation.cartoonize import cartoonize


def test_cartoonize():
    img = Image.new("RGB", (32, 32), (200, 100, 50))
    for i in range(32):
        img.putpixel((i, 16), (0, 0, 0))
    out = cartoonize(img)
    assert out.size == img.size

"""Genesis wave 41: color balance."""

from __future__ import annotations

from PIL import Image
from utils.generation.color_balance import color_balance


def test_color_balance():
    img = Image.new("RGB", (16, 16), (128, 128, 128))
    out = color_balance(img, lift=(0.05, 0, 0), gain=(1.0, 1.0, 0.9))
    assert out.getpixel((8, 8))[0] >= out.getpixel((8, 8))[2]

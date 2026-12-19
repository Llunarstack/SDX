"""Genesis wave 660: brightness."""

from __future__ import annotations

from PIL import Image
from utils.generation.brightness import brightness


def test_brightness():
    img = Image.new("RGB", (4, 4), (100, 100, 100))
    out = brightness(img, amount=20)
    assert out.getpixel((0, 0)) == (120, 120, 120)

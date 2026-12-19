"""Genesis wave 515: kaleidoscope."""

from __future__ import annotations

from PIL import Image
from utils.generation.kaleidoscope import kaleidoscope


def test_kaleidoscope():
    img = Image.new("RGB", (32, 32), (10, 20, 30))
    img.putpixel((4, 4), (255, 0, 0))
    out = kaleidoscope(img)
    assert out.size == img.size

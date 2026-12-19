"""Genesis wave 53: kaleidoscope."""

from __future__ import annotations

from PIL import Image
from utils.generation.kaleidoscope import kaleidoscope


def test_kaleidoscope():
    img = Image.new("RGB", (40, 40), (10, 10, 10))
    img.paste((255, 0, 0), (2, 2, 15, 15))
    out = kaleidoscope(img)
    assert out.size == img.size

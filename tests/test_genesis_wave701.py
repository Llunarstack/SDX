"""Genesis wave 701: border."""

from __future__ import annotations

from PIL import Image
from utils.generation.border import border


def test_border():
    img = Image.new("RGB", (10, 10), (1, 2, 3))
    out = border(img, width=5, color=(9, 9, 9))
    assert out.size == (20, 20)
    assert out.getpixel((0, 0)) == (9, 9, 9)

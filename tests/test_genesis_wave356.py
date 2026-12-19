"""Genesis wave 356: divide blend."""

from __future__ import annotations

from PIL import Image
from utils.generation.div_blend import divide_blend


def test_divide_blend():
    a = Image.new("RGB", (2, 2), (128, 128, 128))
    b = Image.new("RGB", (2, 2), (128, 128, 128))
    out = divide_blend(a, b)
    assert out.getpixel((0, 0))[0] == 255

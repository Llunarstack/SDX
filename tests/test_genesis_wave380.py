"""Genesis wave 380: range blend."""

from __future__ import annotations

from PIL import Image
from utils.generation.range_blend import range_blend


def test_range_blend():
    a = Image.new("RGB", (2, 2), (100, 100, 100))
    b = Image.new("RGB", (2, 2), (110, 110, 110))
    out = range_blend(a, b, threshold=20)
    assert out.getpixel((0, 0)) == (110, 110, 110)

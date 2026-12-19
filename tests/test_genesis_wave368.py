"""Genesis wave 368: color blend."""

from __future__ import annotations

from PIL import Image
from utils.generation.color_blend import color_blend


def test_color_blend():
    a = Image.new("RGB", (4, 4), (40, 40, 40))
    b = Image.new("RGB", (4, 4), (200, 40, 40))
    out = color_blend(a, b)
    assert out.size == (4, 4)

"""Genesis wave 254: darken/lighten blends."""

from __future__ import annotations

from PIL import Image
from utils.generation.darken_blend import darken_blend
from utils.generation.lighten_blend import lighten_blend


def test_darken_lighten():
    a = Image.new("RGB", (2, 2), (100, 50, 0))
    b = Image.new("RGB", (2, 2), (40, 80, 0))
    assert darken_blend(a, b).getpixel((0, 0)) == (40, 50, 0)
    assert lighten_blend(a, b).getpixel((0, 0)) == (100, 80, 0)

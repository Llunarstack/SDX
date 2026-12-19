"""Genesis wave 329: min/max blend aliases."""

from __future__ import annotations

from PIL import Image
from utils.generation.max_blend import max_blend
from utils.generation.min_blend import min_blend


def test_min_max_blend():
    a = Image.new("RGB", (2, 2), (100, 50, 0))
    b = Image.new("RGB", (2, 2), (40, 80, 0))
    assert min_blend(a, b).getpixel((0, 0)) == (40, 50, 0)
    assert max_blend(a, b).getpixel((0, 0)) == (100, 80, 0)

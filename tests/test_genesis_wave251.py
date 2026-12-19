"""Genesis wave 251: subtract blend."""

from __future__ import annotations

from PIL import Image
from utils.generation.subtract_blend import subtract_blend


def test_subtract_blend():
    a = Image.new("RGB", (2, 2), (200, 0, 0))
    b = Image.new("RGB", (2, 2), (50, 0, 0))
    assert subtract_blend(a, b).getpixel((0, 0)) == (150, 0, 0)

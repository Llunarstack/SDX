"""Genesis wave 264: difference blend."""

from __future__ import annotations

from PIL import Image
from utils.generation.difference_blend import difference_blend


def test_difference_blend():
    a = Image.new("RGB", (2, 2), (200, 0, 0))
    b = Image.new("RGB", (2, 2), (50, 0, 0))
    assert difference_blend(a, b).getpixel((0, 0)) == (150, 0, 0)

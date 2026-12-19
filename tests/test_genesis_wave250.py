"""Genesis wave 250: add blend."""

from __future__ import annotations

from PIL import Image
from utils.generation.add_blend import add_blend


def test_add_blend():
    a = Image.new("RGB", (2, 2), (100, 0, 0))
    b = Image.new("RGB", (2, 2), (50, 0, 0))
    assert add_blend(a, b).getpixel((0, 0)) == (150, 0, 0)

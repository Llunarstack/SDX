"""Genesis wave 270: average blend."""

from __future__ import annotations

from PIL import Image
from utils.generation.average_blend import average_blend


def test_average_blend():
    a = Image.new("RGB", (2, 2), (0, 0, 0))
    b = Image.new("RGB", (2, 2), (100, 0, 0))
    assert average_blend(a, b).getpixel((0, 0)) == (50, 0, 0)

"""Genesis wave 326: median blend."""

from __future__ import annotations

from PIL import Image
from utils.generation.median_blend import median_blend


def test_median_blend():
    a = Image.new("RGB", (2, 2), (0, 0, 0))
    b = Image.new("RGB", (2, 2), (100, 0, 0))
    c = Image.new("RGB", (2, 2), (200, 0, 0))
    assert median_blend(a, b, c).getpixel((0, 0)) == (100, 0, 0)

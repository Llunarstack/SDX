"""Genesis wave 245: screen blend."""

from __future__ import annotations

from PIL import Image
from utils.generation.screen_blend import screen_blend


def test_screen_blend():
    a = Image.new("RGB", (4, 4), (100, 100, 100))
    b = Image.new("RGB", (4, 4), (100, 100, 100))
    out = screen_blend(a, b)
    assert out.getpixel((0, 0))[0] > 100

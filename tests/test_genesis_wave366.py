"""Genesis wave 366: luminosity blend."""

from __future__ import annotations

from PIL import Image
from utils.generation.luminosity_blend import luminosity_blend


def test_luminosity_blend():
    a = Image.new("RGB", (4, 4), (200, 40, 40))
    b = Image.new("RGB", (4, 4), (40, 40, 40))
    out = luminosity_blend(a, b)
    assert out.size == (4, 4)
    # darker luma should pull down
    assert out.getpixel((0, 0))[0] < 200

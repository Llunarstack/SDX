"""Genesis wave 308: heat LUT."""

from __future__ import annotations

from PIL import Image
from utils.generation.heat_map_lut import heat_lut


def test_heat_lut():
    g = Image.new("L", (4, 4), 200)
    out = heat_lut(g)
    assert out.mode == "RGB" and out.getpixel((0, 0))[0] == 255

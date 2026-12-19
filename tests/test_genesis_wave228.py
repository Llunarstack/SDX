"""Genesis wave 228: fill holes."""

from __future__ import annotations

from PIL import Image, ImageDraw
from utils.generation.fill_holes import fill_holes


def test_fill_holes():
    m = Image.new("L", (24, 24), 0)
    draw = ImageDraw.Draw(m)
    draw.ellipse([4, 4, 19, 19], fill=255)
    draw.ellipse([10, 10, 13, 13], fill=0)  # hole
    filled = fill_holes(m, radius=2)
    assert filled.getpixel((11, 11)) == 255

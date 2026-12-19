"""Genesis wave 97: checkerboard."""

from __future__ import annotations

from PIL import Image
from utils.generation.checkerboard import checkerboard, composite_over_checker


def test_checker():
    bg = checkerboard((32, 32), cell=4)
    assert bg.getpixel((0, 0)) != bg.getpixel((4, 0))
    rgba = Image.new("RGBA", (32, 32), (255, 0, 0, 128))
    assert composite_over_checker(rgba).size == (32, 32)

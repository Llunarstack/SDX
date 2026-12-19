"""Genesis wave 111: fill rect."""

from __future__ import annotations

from PIL import Image
from utils.generation.fill_rect import fill_rect


def test_fill_rect():
    img = Image.new("RGB", (20, 20), (0, 0, 0))
    out = fill_rect(img, (5, 5, 14, 14), (255, 0, 0))
    assert out.getpixel((10, 10)) == (255, 0, 0)
    assert out.getpixel((0, 0)) == (0, 0, 0)

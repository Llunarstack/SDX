"""Genesis wave 157: mask grow/erode."""

from __future__ import annotations

from PIL import Image, ImageDraw
from utils.generation.mask_grow import grow_mask


def test_grow_and_erode():
    m = Image.new("L", (32, 32), 0)
    draw = ImageDraw.Draw(m)
    draw.rectangle([12, 12, 19, 19], fill=255)
    grown = grow_mask(m, pixels=2)
    eroded = grow_mask(m, pixels=-2)
    assert grown.getpixel((10, 12)) == 255
    assert eroded.getpixel((12, 12)) == 0
    assert grow_mask(m, pixels=0).size == m.size

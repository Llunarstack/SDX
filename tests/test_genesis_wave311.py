"""Genesis wave 311: stamp mask."""

from __future__ import annotations

from PIL import Image
from utils.generation.stamp_mask import stamp_mask


def test_stamp_mask():
    bg = Image.new("RGB", (8, 8), (0, 0, 0))
    fg = Image.new("RGB", (8, 8), (255, 0, 0))
    mask = Image.new("L", (8, 8), 0)
    mask.putpixel((4, 4), 255)
    out = stamp_mask(bg, fg, mask)
    assert out.getpixel((4, 4)) == (255, 0, 0)
    assert out.getpixel((0, 0)) == (0, 0, 0)

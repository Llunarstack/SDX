"""Genesis wave 201: palette swap."""

from __future__ import annotations

from PIL import Image
from utils.generation.palette_swap import palette_swap


def test_palette_swap():
    img = Image.new("RGB", (4, 4), (250, 10, 10))
    out = palette_swap(img, [(0, 0, 0), (255, 0, 0), (0, 255, 0)])
    assert out.getpixel((0, 0)) == (255, 0, 0)

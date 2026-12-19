"""Genesis wave 217: reflect pad."""

from __future__ import annotations

from PIL import Image
from utils.generation.edge_pad_reflect import reflect_pad


def test_reflect_pad():
    img = Image.new("RGB", (4, 4), (0, 0, 0))
    img.putpixel((0, 0), (255, 0, 0))
    out = reflect_pad(img, pad=1)
    assert out.size == (6, 6)
    assert out.getpixel((1, 1)) == (255, 0, 0)

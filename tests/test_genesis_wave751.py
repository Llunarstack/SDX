"""Genesis wave 751: expand_canvas."""

from __future__ import annotations

from PIL import Image
from utils.generation.expand_canvas import expand_canvas


def test_expand_canvas():
    img = Image.new("RGB", (10, 10), (5, 5, 5))
    out = expand_canvas(img, (20, 20), fill=(0, 0, 0))
    assert out.size == (20, 20)
    assert out.getpixel((0, 0)) == (0, 0, 0)
    assert out.getpixel((10, 10)) == (5, 5, 5)

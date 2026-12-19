"""Genesis wave 130: center crop."""

from __future__ import annotations

from PIL import Image
from utils.generation.center_crop import center_crop


def test_center_crop():
    img = Image.new("RGB", (40, 40), (0, 0, 0))
    img.paste((255, 0, 0), (15, 15, 25, 25))
    out = center_crop(img, 20, 20)
    assert out.size == (20, 20)
    assert out.getpixel((10, 10)) == (255, 0, 0)

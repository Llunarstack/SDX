"""Genesis wave 588: watercolor."""

from __future__ import annotations

from PIL import Image
from utils.generation.watercolor import watercolor


def test_watercolor():
    img = Image.new("RGB", (24, 24), (180, 120, 90))
    img.putpixel((12, 12), (0, 0, 0))
    out = watercolor(img)
    assert out.size == img.size

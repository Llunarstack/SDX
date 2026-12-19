"""Genesis wave 471: auto_levels."""

from __future__ import annotations

from PIL import Image
from utils.generation.auto_levels import auto_levels


def test_auto_levels():
    img = Image.new("RGB", (4, 4), (50, 50, 50))
    img.putpixel((0, 0), (150, 150, 150))
    out = auto_levels(img)
    assert out.getpixel((0, 0))[0] == 255

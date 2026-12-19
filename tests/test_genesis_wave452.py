"""Genesis wave 452: levels."""

from __future__ import annotations

from PIL import Image
from utils.generation.levels import levels


def test_levels():
    img = Image.new("RGB", (4, 4), (128, 128, 128))
    out = levels(img, in_black=0, in_white=255, gamma=1.0)
    assert out.getpixel((0, 0)) == (128, 128, 128)

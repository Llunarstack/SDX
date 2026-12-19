"""Genesis wave 761: fill_alpha."""

from __future__ import annotations

from PIL import Image
from utils.generation.fill_alpha import fill_alpha


def test_fill_alpha():
    img = Image.new("RGB", (2, 2), (1, 2, 3))
    out = fill_alpha(img, 64)
    assert out.getpixel((0, 0))[3] == 64

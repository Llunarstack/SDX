"""Genesis wave 655: contrast."""

from __future__ import annotations

from PIL import Image
from utils.generation.contrast import contrast


def test_contrast():
    img = Image.new("RGB", (4, 4), (100, 100, 100))
    out = contrast(img, amount=2.0)
    # (100-128)*2+128 = 72
    assert out.getpixel((0, 0))[0] == 72

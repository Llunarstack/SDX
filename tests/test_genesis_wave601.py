"""Genesis wave 601: oil_slick."""

from __future__ import annotations

from PIL import Image
from utils.generation.oil_slick import oil_slick


def test_oil_slick():
    img = Image.new("RGB", (16, 16), (100, 100, 100))
    out = oil_slick(img, amount=0.5)
    assert out.size == img.size

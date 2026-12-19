"""Genesis wave 233: desaturate."""

from __future__ import annotations

from PIL import Image
from utils.generation.desaturate import desaturate


def test_desaturate():
    img = Image.new("RGB", (4, 4), (255, 0, 0))
    full = desaturate(img, amount=1.0)
    r, g, b = full.getpixel((0, 0))
    assert r == g == b
    none = desaturate(img, amount=0.0)
    assert none.getpixel((0, 0)) == (255, 0, 0)

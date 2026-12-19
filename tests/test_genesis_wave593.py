"""Genesis wave 593: pencil_sketch."""

from __future__ import annotations

from PIL import Image
from utils.generation.pencil_sketch import pencil_sketch


def test_pencil_sketch():
    img = Image.new("RGB", (24, 24), (200, 200, 200))
    for i in range(24):
        img.putpixel((i, i), (0, 0, 0))
    out = pencil_sketch(img)
    assert out.size == img.size

"""Genesis wave 103: rotate/flip."""

from __future__ import annotations

from PIL import Image
from utils.generation.rotate_exact import flip_h, flip_v, rotate90


def test_rotate_flip():
    img = Image.new("RGB", (30, 10), (0, 0, 0))
    img.putpixel((0, 0), (255, 0, 0))
    r = rotate90(img, k=1)
    assert r.size == (10, 30)
    assert flip_h(img).getpixel((29, 0)) == (255, 0, 0)
    assert flip_v(img).getpixel((0, 9)) == (255, 0, 0)

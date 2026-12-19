"""Genesis wave 678: grayscale."""

from __future__ import annotations

from PIL import Image
from utils.generation.grayscale import grayscale


def test_grayscale():
    img = Image.new("RGB", (4, 4), (255, 0, 0))
    out = grayscale(img)
    px = out.getpixel((0, 0))
    assert px[0] == px[1] == px[2]

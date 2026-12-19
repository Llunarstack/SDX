"""Genesis wave 317: AND blend."""

from __future__ import annotations

from PIL import Image
from utils.generation.and_blend import and_blend


def test_and_blend():
    a = Image.new("RGB", (2, 2), (255, 255, 255))
    b = Image.new("RGB", (2, 2), (0, 128, 255))
    assert and_blend(a, b).getpixel((0, 0)) == (0, 128, 255)

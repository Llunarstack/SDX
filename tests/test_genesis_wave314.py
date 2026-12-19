"""Genesis wave 314: xor blend."""

from __future__ import annotations

from PIL import Image
from utils.generation.xor_blend import xor_blend


def test_xor_blend():
    a = Image.new("RGB", (2, 2), (255, 0, 0))
    b = Image.new("RGB", (2, 2), (255, 0, 0))
    assert xor_blend(a, b).getpixel((0, 0)) == (0, 0, 0)

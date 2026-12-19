"""Genesis wave 242: multiply blend."""

from __future__ import annotations

from PIL import Image
from utils.generation.multiply_blend import multiply_blend


def test_multiply_blend():
    a = Image.new("RGB", (4, 4), (200, 200, 200))
    b = Image.new("RGB", (4, 4), (128, 128, 128))
    out = multiply_blend(a, b)
    assert out.getpixel((0, 0))[0] < 200

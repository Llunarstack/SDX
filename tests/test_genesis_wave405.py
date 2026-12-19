"""Genesis wave 405: porter XOR."""

from __future__ import annotations

from PIL import Image
from utils.generation.xor_porter import xor_porter


def test_xor_porter():
    a = Image.new("RGBA", (4, 4), (255, 0, 0, 255))
    b = Image.new("RGBA", (4, 4), (0, 255, 0, 255))
    out = xor_porter(a, b)
    # both fully opaque → transparent result
    assert out.getpixel((0, 0))[3] == 0

"""Genesis wave 759: multiply_alpha."""

from __future__ import annotations

from PIL import Image
from utils.generation.multiply_alpha import multiply_alpha


def test_multiply_alpha():
    img = Image.new("RGBA", (2, 2), (10, 20, 30, 200))
    out = multiply_alpha(img, 0.5)
    assert out.getpixel((0, 0))[3] == 100

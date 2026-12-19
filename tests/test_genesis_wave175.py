"""Genesis wave 175: border pad."""

from __future__ import annotations

from PIL import Image
from utils.generation.border_pad import border_pad


def test_border_pad():
    img = Image.new("RGB", (10, 10), (5, 5, 5))
    out = border_pad(img, pad=2, fill=(0, 0, 0))
    assert out.size == (14, 14)
    assert out.getpixel((0, 0)) == (0, 0, 0)
    assert out.getpixel((2, 2)) == (5, 5, 5)

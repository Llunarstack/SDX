"""Genesis wave 323: NOT blend."""

from __future__ import annotations

from PIL import Image
from utils.generation.not_blend import not_blend


def test_not_blend():
    a = Image.new("RGB", (2, 2), (0, 0, 0))
    out = not_blend(a)
    assert out.getpixel((0, 0)) == (255, 255, 255)

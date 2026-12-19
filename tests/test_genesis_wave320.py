"""Genesis wave 320: OR blend."""

from __future__ import annotations

from PIL import Image
from utils.generation.or_blend import or_blend


def test_or_blend():
    a = Image.new("RGB", (2, 2), (0, 0, 0))
    b = Image.new("RGB", (2, 2), (1, 2, 3))
    assert or_blend(a, b).getpixel((0, 0)) == (1, 2, 3)

"""Genesis wave 331: geometric blend."""

from __future__ import annotations

from PIL import Image
from utils.generation.geometric_blend import geometric_blend


def test_geometric_blend():
    a = Image.new("RGB", (2, 2), (100, 0, 0))
    b = Image.new("RGB", (2, 2), (100, 0, 0))
    assert geometric_blend(a, b).getpixel((0, 0))[0] == 100

"""Genesis wave 362: add_mean blend."""

from __future__ import annotations

from PIL import Image
from utils.generation.add_mean_blend import add_mean_blend


def test_add_mean_blend():
    a = Image.new("RGB", (2, 2), (100, 100, 100))
    b = Image.new("RGB", (2, 2), (200, 200, 200))
    out = add_mean_blend(a, b)
    assert out.getpixel((0, 0))[0] > 100

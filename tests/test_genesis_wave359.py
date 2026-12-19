"""Genesis wave 359: sub_mean blend."""

from __future__ import annotations

from PIL import Image
from utils.generation.sub_mean_blend import sub_mean_blend


def test_sub_mean_blend():
    a = Image.new("RGB", (2, 2), (200, 200, 200))
    b = Image.new("RGB", (2, 2), (100, 100, 100))
    out = sub_mean_blend(a, b)
    assert out.getpixel((0, 0))[0] > 200

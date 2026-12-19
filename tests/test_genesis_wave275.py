"""Genesis wave 275: linear burn."""

from __future__ import annotations

from PIL import Image
from utils.generation.linear_burn import linear_burn


def test_linear_burn():
    a = Image.new("RGB", (2, 2), (200, 200, 200))
    b = Image.new("RGB", (2, 2), (200, 200, 200))
    out = linear_burn(a, b)
    # 200/255 + 200/255 - 1 ≈ 0.57 → ~145
    assert 130 < out.getpixel((0, 0))[0] < 160

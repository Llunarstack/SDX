"""Genesis wave 278: linear dodge."""

from __future__ import annotations

from PIL import Image
from utils.generation.linear_dodge import linear_dodge


def test_linear_dodge():
    a = Image.new("RGB", (2, 2), (100, 0, 0))
    b = Image.new("RGB", (2, 2), (20, 0, 0))
    assert linear_dodge(a, b).getpixel((0, 0)) == (120, 0, 0)

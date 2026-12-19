"""Genesis wave 561: darken_stack."""

from __future__ import annotations

from PIL import Image
from pipelines.video.darken_stack import darken_stack


def test_darken_stack():
    a = Image.new("RGB", (2, 2), (100, 50, 10))
    b = Image.new("RGB", (2, 2), (20, 80, 30))
    assert darken_stack([a, b]).getpixel((0, 0)) == (20, 50, 10)

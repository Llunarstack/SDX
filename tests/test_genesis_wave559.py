"""Genesis wave 559: darken_stack_img."""

from __future__ import annotations

from PIL import Image
from utils.generation.darken_stack_img import darken_stack_img


def test_darken_stack_img():
    a = Image.new("RGB", (2, 2), (100, 50, 10))
    b = Image.new("RGB", (2, 2), (20, 80, 30))
    assert darken_stack_img(a, b).getpixel((0, 0)) == (20, 50, 10)

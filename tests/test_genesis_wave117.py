"""Genesis wave 117: copy canvas."""

from __future__ import annotations

from PIL import Image
from utils.generation.copy_canvas import copy_canvas


def test_copy():
    img = Image.new("RGB", (4, 4), (9, 9, 9))
    c = copy_canvas(img)
    c.putpixel((0, 0), (1, 2, 3))
    assert img.getpixel((0, 0)) == (9, 9, 9)

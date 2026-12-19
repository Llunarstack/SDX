"""Genesis wave 424: clear alias."""

from __future__ import annotations

from PIL import Image
from utils.generation.clear import clear


def test_clear():
    assert clear(Image.new("RGB", (2, 2))).getpixel((0, 0))[3] == 0

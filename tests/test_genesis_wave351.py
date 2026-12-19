"""Genesis wave 351: grain extract."""

from __future__ import annotations

from PIL import Image
from utils.generation.grain_extract import grain_extract


def test_grain_extract():
    a = Image.new("RGB", (2, 2), (200, 200, 200))
    b = Image.new("RGB", (2, 2), (150, 150, 150))
    assert grain_extract(a, b).getpixel((0, 0)) == (178, 178, 178)

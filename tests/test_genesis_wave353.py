"""Genesis wave 353: grain merge."""

from __future__ import annotations

from PIL import Image
from utils.generation.grain_merge import grain_merge


def test_grain_merge():
    a = Image.new("RGB", (2, 2), (100, 100, 100))
    b = Image.new("RGB", (2, 2), (150, 150, 150))
    assert grain_merge(a, b).getpixel((0, 0)) == (122, 122, 122)

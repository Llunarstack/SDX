"""Genesis wave 295: reflect blend."""

from __future__ import annotations

from PIL import Image
from utils.generation.reflect_blend import reflect_blend


def test_reflect_blend():
    a = Image.new("RGB", (2, 2), (100, 100, 100))
    b = Image.new("RGB", (2, 2), (50, 50, 50))
    assert reflect_blend(a, b).size == (2, 2)

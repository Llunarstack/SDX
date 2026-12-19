"""Genesis wave 377: value blend."""

from __future__ import annotations

from PIL import Image
from utils.generation.value_blend import value_blend


def test_value_blend():
    a = Image.new("RGB", (2, 2), (200, 40, 40))
    b = Image.new("RGB", (2, 2), (40, 40, 40))
    assert value_blend(a, b).size == (2, 2)

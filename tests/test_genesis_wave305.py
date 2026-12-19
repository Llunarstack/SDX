"""Genesis wave 305: freeze blend."""

from __future__ import annotations

from PIL import Image
from utils.generation.freeze_blend import freeze_blend


def test_freeze_blend():
    a = Image.new("RGB", (2, 2), (100, 100, 100))
    b = Image.new("RGB", (2, 2), (50, 50, 50))
    assert freeze_blend(a, b).size == (2, 2)

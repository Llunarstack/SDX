"""Genesis wave 371: hue blend."""

from __future__ import annotations

from PIL import Image
from utils.generation.hue_blend import hue_blend


def test_hue_blend():
    a = Image.new("RGB", (4, 4), (100, 100, 100))
    b = Image.new("RGB", (4, 4), (200, 50, 50))
    assert hue_blend(a, b).size == (4, 4)

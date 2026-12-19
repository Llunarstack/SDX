"""Genesis wave 374: saturation blend."""

from __future__ import annotations

from PIL import Image
from utils.generation.saturation_blend import saturation_blend


def test_saturation_blend():
    a = Image.new("RGB", (4, 4), (120, 120, 120))
    b = Image.new("RGB", (4, 4), (255, 0, 0))
    assert saturation_blend(a, b).size == (4, 4)

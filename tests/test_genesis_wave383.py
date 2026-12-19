"""Genesis wave 383: dissolve blend."""

from __future__ import annotations

from PIL import Image
from utils.generation.dissolve_blend import dissolve_blend


def test_dissolve_blend():
    a = Image.new("RGB", (8, 8), (0, 0, 0))
    b = Image.new("RGB", (8, 8), (255, 0, 0))
    out = dissolve_blend(a, b, amount=1.0, seed=1)
    assert out.getpixel((0, 0)) == (255, 0, 0)
    out0 = dissolve_blend(a, b, amount=0.0, seed=1)
    assert out0.getpixel((0, 0)) == (0, 0, 0)

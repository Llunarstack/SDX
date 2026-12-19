"""Genesis wave 298: glow blend."""

from __future__ import annotations

from PIL import Image
from utils.generation.glow_blend import glow_blend


def test_glow_blend():
    a = Image.new("RGB", (8, 8), (20, 20, 20))
    b = Image.new("RGB", (8, 8), (200, 200, 200))
    assert glow_blend(a, b, radius=1.0).size == (8, 8)

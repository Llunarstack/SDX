"""Genesis wave 289: hard mix."""

from __future__ import annotations

from PIL import Image
from utils.generation.hard_mix import hard_mix


def test_hard_mix():
    a = Image.new("RGB", (2, 2), (200, 200, 200))
    b = Image.new("RGB", (2, 2), (200, 200, 200))
    out = hard_mix(a, b)
    assert out.getpixel((0, 0)) in {(0, 0, 0), (255, 255, 255)}

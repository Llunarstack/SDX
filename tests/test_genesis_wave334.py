"""Genesis wave 334: harmonic blend."""

from __future__ import annotations

from PIL import Image
from utils.generation.harmonic_blend import harmonic_blend


def test_harmonic_blend():
    a = Image.new("RGB", (2, 2), (100, 0, 0))
    b = Image.new("RGB", (2, 2), (100, 0, 0))
    assert harmonic_blend(a, b).getpixel((0, 0))[0] == 100

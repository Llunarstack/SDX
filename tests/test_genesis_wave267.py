"""Genesis wave 267: exclusion blend."""

from __future__ import annotations

from PIL import Image
from utils.generation.exclusion_blend import exclusion_blend


def test_exclusion_blend():
    a = Image.new("RGB", (2, 2), (255, 0, 0))
    b = Image.new("RGB", (2, 2), (255, 0, 0))
    # identical → blackish via exclusion
    out = exclusion_blend(a, b)
    assert out.getpixel((0, 0))[0] < 10

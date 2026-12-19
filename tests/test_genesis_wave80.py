"""Genesis wave 80: crossfade."""

from __future__ import annotations

from PIL import Image
from utils.generation.crossfade import crossfade


def test_crossfade():
    a = Image.new("RGB", (12, 12), (0, 0, 0))
    b = Image.new("RGB", (12, 12), (255, 0, 0))
    m = crossfade(a, b, 0.5)
    assert 100 < m.getpixel((6, 6))[0] < 160

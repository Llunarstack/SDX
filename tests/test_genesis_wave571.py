"""Genesis wave 571: night_vision."""

from __future__ import annotations

from PIL import Image
from utils.generation.night_vision import night_vision


def test_night_vision():
    img = Image.new("RGB", (8, 8), (100, 100, 100))
    out = night_vision(img, grain=0.0, seed=1)
    px = out.getpixel((0, 0))
    assert px[1] >= px[0] and px[1] >= px[2]

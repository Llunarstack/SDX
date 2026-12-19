"""Genesis wave 511: glitch_slice."""

from __future__ import annotations

from PIL import Image
from utils.generation.glitch_slice import glitch_slice


def test_glitch_slice():
    img = Image.new("RGB", (32, 32), (100, 100, 100))
    out = glitch_slice(img, band_h=4, max_shift=5, seed=3)
    assert out.size == img.size

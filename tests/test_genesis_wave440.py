"""Genesis wave 440: vignette."""

from __future__ import annotations

from PIL import Image
from utils.generation.vignette import vignette


def test_vignette():
    img = Image.new("RGB", (32, 32), (200, 200, 200))
    out = vignette(img, strength=0.8)
    assert out.getpixel((0, 0))[0] < out.getpixel((16, 16))[0]

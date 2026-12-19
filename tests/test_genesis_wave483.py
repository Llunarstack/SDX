"""Genesis wave 483: opacity."""

from __future__ import annotations

from PIL import Image
from utils.generation.opacity import opacity


def test_opacity():
    img = Image.new("RGB", (2, 2), (10, 20, 30))
    out = opacity(img, 0.5)
    assert out.mode == "RGBA"
    assert out.getpixel((0, 0))[3] == 127 or out.getpixel((0, 0))[3] == 128

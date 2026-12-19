"""Genesis wave 530: scanlines."""

from __future__ import annotations

from PIL import Image
from utils.generation.scanlines import scanlines


def test_scanlines():
    img = Image.new("RGB", (8, 8), (200, 200, 200))
    out = scanlines(img, strength=0.5, period=2)
    assert out.getpixel((0, 0))[0] < 200

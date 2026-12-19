"""Genesis wave 604: neon_glow."""

from __future__ import annotations

from PIL import Image
from utils.generation.neon_glow import neon_glow


def test_neon_glow():
    img = Image.new("RGB", (24, 24), (10, 10, 10))
    img.putpixel((12, 12), (255, 255, 255))
    out = neon_glow(img, threshold=200, radius=2.0)
    assert out.size == img.size

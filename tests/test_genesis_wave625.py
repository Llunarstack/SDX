"""Genesis wave 625: clarity."""

from __future__ import annotations

from PIL import Image
from utils.generation.clarity import clarity


def test_clarity():
    img = Image.new("RGB", (32, 32), (100, 100, 100))
    img.putpixel((16, 16), (200, 200, 200))
    out = clarity(img, amount=0.5, radius=3.0)
    assert out.size == img.size

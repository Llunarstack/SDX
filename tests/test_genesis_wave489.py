"""Genesis wave 489: bloom."""

from __future__ import annotations

from PIL import Image
from utils.generation.bloom import bloom


def test_bloom():
    img = Image.new("RGB", (32, 32), (10, 10, 10))
    img.putpixel((16, 16), (255, 255, 255))
    out = bloom(img, threshold=200, radius=2.0)
    assert out.size == img.size

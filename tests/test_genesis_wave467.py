"""Genesis wave 467: emboss."""

from __future__ import annotations

from PIL import Image
from utils.generation.emboss import emboss


def test_emboss():
    img = Image.new("RGB", (16, 16), (100, 100, 100))
    img.putpixel((8, 8), (200, 200, 200))
    out = emboss(img)
    assert out.size == (16, 16)

"""Genesis wave 546: anaglyph."""

from __future__ import annotations

from PIL import Image
from utils.generation.anaglyph import anaglyph


def test_anaglyph():
    img = Image.new("RGB", (20, 10), (128, 128, 128))
    out = anaglyph(img, shift=3)
    assert out.size == img.size

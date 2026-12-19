"""Genesis wave 563: bleach_bypass."""

from __future__ import annotations

from PIL import Image
from utils.generation.bleach_bypass import bleach_bypass


def test_bleach_bypass():
    img = Image.new("RGB", (8, 8), (200, 100, 50))
    out = bleach_bypass(img, amount=0.7)
    assert out.size == img.size

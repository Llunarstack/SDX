"""Genesis wave 617: split_tone."""

from __future__ import annotations

from PIL import Image
from utils.generation.split_tone import split_tone


def test_split_tone():
    img = Image.new("RGB", (8, 8), (128, 128, 128))
    out = split_tone(img, amount=0.5)
    assert out.size == img.size

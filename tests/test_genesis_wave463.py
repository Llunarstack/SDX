"""Genesis wave 463: posterize."""

from __future__ import annotations

from PIL import Image
from utils.generation.posterize import posterize


def test_posterize():
    img = Image.new("RGB", (2, 2), (255, 128, 64))
    out = posterize(img, bits=2)
    assert out.size == (2, 2)

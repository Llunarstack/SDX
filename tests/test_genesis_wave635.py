"""Genesis wave 635: structure."""

from __future__ import annotations

from PIL import Image
from utils.generation.structure import structure


def test_structure():
    img = Image.new("RGB", (24, 24), (100, 100, 100))
    out = structure(img, amount=0.5)
    assert out.size == img.size

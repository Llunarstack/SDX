"""Genesis wave 746: inset."""

from __future__ import annotations

from PIL import Image
from utils.generation.inset import inset


def test_inset():
    img = Image.new("RGB", (20, 20), (1, 2, 3))
    out = inset(img, px=2)
    assert out.size == (16, 16)

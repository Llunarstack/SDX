"""Genesis wave 567: technicolor."""

from __future__ import annotations

from PIL import Image
from utils.generation.technicolor import technicolor


def test_technicolor():
    img = Image.new("RGB", (8, 8), (100, 150, 200))
    out = technicolor(img, amount=0.5)
    assert out.size == img.size

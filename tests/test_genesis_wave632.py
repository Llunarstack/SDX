"""Genesis wave 632: vibrance."""

from __future__ import annotations

from PIL import Image
from utils.generation.vibrance import vibrance


def test_vibrance():
    img = Image.new("RGB", (8, 8), (140, 120, 100))
    out = vibrance(img, amount=0.5)
    assert out.size == img.size

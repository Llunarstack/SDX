"""Genesis wave 657: saturation."""

from __future__ import annotations

from PIL import Image
from utils.generation.saturation import saturation


def test_saturation():
    img = Image.new("RGB", (4, 4), (150, 100, 50))
    out = saturation(img, amount=1.5)
    assert out.size == img.size

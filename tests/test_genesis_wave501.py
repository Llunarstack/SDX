"""Genesis wave 501: radial_blur."""

from __future__ import annotations

from PIL import Image
from utils.generation.radial_blur import radial_blur


def test_radial_blur():
    img = Image.new("RGB", (32, 32), (50, 50, 50))
    out = radial_blur(img, amount=0.1, samples=4)
    assert out.size == img.size

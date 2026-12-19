"""Genesis wave 460: solarize."""

from __future__ import annotations

from PIL import Image
from utils.generation.solarize import solarize


def test_solarize():
    img = Image.new("RGB", (2, 2), (200, 200, 200))
    out = solarize(img, threshold=128)
    assert out.getpixel((0, 0)) == (55, 55, 55)

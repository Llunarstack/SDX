"""Genesis wave 554: cross_process."""

from __future__ import annotations

from PIL import Image
from utils.generation.cross_process import cross_process


def test_cross_process():
    img = Image.new("RGB", (8, 8), (128, 128, 128))
    out = cross_process(img, amount=0.5)
    assert out.size == img.size

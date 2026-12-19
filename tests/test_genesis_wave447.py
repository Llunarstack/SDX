"""Genesis wave 447: pixelate."""

from __future__ import annotations

from PIL import Image
from utils.generation.pixelate import pixelate


def test_pixelate():
    img = Image.new("RGB", (32, 32), (10, 20, 30))
    out = pixelate(img, block=8)
    assert out.size == (32, 32)

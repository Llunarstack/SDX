"""Genesis wave 683: threshold_bw."""

from __future__ import annotations

from PIL import Image
from utils.generation.threshold_bw import threshold_bw


def test_threshold_bw():
    img = Image.new("RGB", (2, 2), (200, 200, 200))
    img.putpixel((0, 0), (10, 10, 10))
    out = threshold_bw(img, threshold=128)
    assert out.getpixel((0, 0)) == (0, 0, 0)
    assert out.getpixel((1, 1)) == (255, 255, 255)

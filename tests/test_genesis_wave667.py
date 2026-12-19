"""Genesis wave 667: hue_rotate."""

from __future__ import annotations

from PIL import Image
from utils.generation.hue_rotate import hue_rotate


def test_hue_rotate():
    img = Image.new("RGB", (4, 4), (200, 50, 50))
    out = hue_rotate(img, degrees=120)
    assert out.size == img.size

"""Genesis wave 710: crop_box."""

from __future__ import annotations

from PIL import Image
from utils.generation.crop_box import crop_box


def test_crop_box():
    img = Image.new("RGB", (20, 20), (0, 0, 0))
    out = crop_box(img, (2, 2, 10, 10))
    assert out.size == (8, 8)

"""Genesis wave 239: crop to aspect."""

from __future__ import annotations

from PIL import Image
from utils.generation.crop_center_ratio import crop_center_ratio


def test_crop_center_ratio():
    img = Image.new("RGB", (40, 20), (1, 2, 3))
    out = crop_center_ratio(img, "1:1")
    assert out.size == (20, 20)

"""Genesis wave 186: safe crop."""

from __future__ import annotations

from PIL import Image
from utils.generation.safe_crop import safe_crop


def test_safe_crop():
    img = Image.new("RGB", (20, 20), (1, 2, 3))
    out = safe_crop(img, (-5, -5, 10, 10))
    assert out.size == (10, 10)

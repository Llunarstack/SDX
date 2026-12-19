"""Genesis wave 690: rotate90."""

from __future__ import annotations

from PIL import Image
from utils.generation.rotate90 import rotate90


def test_rotate90():
    img = Image.new("RGB", (4, 2), (10, 20, 30))
    out = rotate90(img, k=1)
    assert out.size == (2, 4)

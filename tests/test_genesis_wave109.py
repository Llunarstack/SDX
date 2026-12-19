"""Genesis wave 109: nearest resize."""

from __future__ import annotations

from PIL import Image
from utils.generation.nearest_resize import nearest_resize


def test_nearest():
    img = Image.new("RGB", (4, 4), (0, 0, 0))
    img.putpixel((0, 0), (255, 0, 0))
    out = nearest_resize(img, (8, 8))
    assert out.size == (8, 8)
    assert out.getpixel((0, 0)) == (255, 0, 0)

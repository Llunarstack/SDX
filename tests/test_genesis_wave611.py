"""Genesis wave 611: selective_color."""

from __future__ import annotations

from PIL import Image
from utils.generation.selective_color import selective_color


def test_selective_color():
    img = Image.new("RGB", (4, 4), (100, 100, 100))
    out = selective_color(img, channel="r", amount=1.5)
    assert out.getpixel((0, 0))[0] > 100

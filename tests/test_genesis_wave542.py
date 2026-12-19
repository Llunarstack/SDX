"""Genesis wave 542: letterbox_bars."""

from __future__ import annotations

from PIL import Image
from utils.generation.letterbox_bars import letterbox_bars


def test_letterbox_bars():
    img = Image.new("RGB", (40, 40), (200, 200, 200))
    out = letterbox_bars(img, bar_ratio=0.1)
    assert out.getpixel((20, 0)) == (0, 0, 0)
    assert out.getpixel((20, 20))[0] > 0

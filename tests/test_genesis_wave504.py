"""Genesis wave 504: oil_paint."""

from __future__ import annotations

from PIL import Image
from utils.generation.oil_paint import oil_paint


def test_oil_paint():
    img = Image.new("RGB", (24, 24), (80, 120, 160))
    out = oil_paint(img, radius=2, levels=8)
    assert out.size == img.size

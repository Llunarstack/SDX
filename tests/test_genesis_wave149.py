"""Genesis wave 149: composition guidelines."""

from __future__ import annotations

from PIL import Image
from utils.generation.guidelines import draw_guidelines


def test_draw_guidelines_thirds():
    img = Image.new("RGB", (30, 30), (10, 10, 10))
    out = draw_guidelines(img, mode="thirds")
    assert out.mode == "RGBA" and out.size == (30, 30)
    # guideline pixels should differ from base
    assert out.getpixel((10, 0))[3] > 0 or out.getpixel((0, 10))[3] > 0

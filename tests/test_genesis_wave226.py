"""Genesis wave 226: round corners."""

from __future__ import annotations

from PIL import Image
from utils.generation.round_corners import round_corners


def test_round_corners():
    img = Image.new("RGB", (32, 32), (10, 20, 30))
    out = round_corners(img, radius=8)
    assert out.mode == "RGBA"
    assert out.getpixel((0, 0))[3] == 0
    assert out.getpixel((16, 16))[3] == 255

"""Genesis wave 212: color matrix / sepia."""

from __future__ import annotations

from PIL import Image
from utils.generation.sepia_matrix import SEPIA, apply_color_matrix


def test_sepia_matrix():
    img = Image.new("RGB", (4, 4), (200, 100, 50))
    out = apply_color_matrix(img, SEPIA)
    assert out.mode == "RGB" and out.getpixel((0, 0)) != (200, 100, 50)

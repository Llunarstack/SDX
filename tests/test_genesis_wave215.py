"""Genesis wave 215: mirror tile."""

from __future__ import annotations

from PIL import Image
from utils.generation.mirror_tile import mirror_tile


def test_mirror_tile():
    img = Image.new("RGB", (8, 8), (1, 2, 3))
    img.putpixel((0, 0), (255, 0, 0))
    out = mirror_tile(img, tiles_x=2, tiles_y=2)
    assert out.size == (16, 16)
    assert out.getpixel((0, 0)) == (255, 0, 0)
    assert out.getpixel((15, 0)) == (255, 0, 0)  # mirrored

"""Genesis wave 160: tile grid split/merge."""

from __future__ import annotations

from PIL import Image
from utils.generation.tile_grid import iter_tiles, merge_tiles


def test_tile_grid_roundtrip():
    img = Image.new("RGB", (50, 40), (10, 20, 30))
    tiles = iter_tiles(img, tile=16, overlap=0)
    assert len(tiles) >= 4
    out = merge_tiles(tiles, size=img.size)
    assert out.size == img.size
    assert out.getpixel((0, 0)) == (10, 20, 30)

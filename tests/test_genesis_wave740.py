"""Genesis wave 740: mosaic_tiles."""

from __future__ import annotations

from PIL import Image
from utils.generation.mosaic_tiles import mosaic_tiles


def test_mosaic_tiles():
    img = Image.new("RGB", (16, 16), (100, 150, 200))
    out = mosaic_tiles(img, tile=4)
    assert out.size == img.size

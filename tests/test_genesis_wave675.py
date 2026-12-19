"""Genesis wave 675: sepia."""

from __future__ import annotations

from PIL import Image
from utils.generation.sepia import sepia


def test_sepia():
    img = Image.new("RGB", (4, 4), (100, 100, 100))
    out = sepia(img)
    px = out.getpixel((0, 0))
    assert px[0] >= px[1] >= px[2]

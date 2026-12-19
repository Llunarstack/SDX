"""Genesis wave 629: dehaze."""

from __future__ import annotations

from PIL import Image
from utils.generation.dehaze import dehaze


def test_dehaze():
    img = Image.new("RGB", (16, 16), (180, 190, 200))
    out = dehaze(img, amount=0.4)
    assert out.size == img.size

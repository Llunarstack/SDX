"""Genesis wave 686: mirror_v."""

from __future__ import annotations

from PIL import Image
from utils.generation.mirror_v import mirror_v


def test_mirror_v():
    img = Image.new("RGB", (2, 4), (0, 0, 0))
    img.putpixel((0, 0), (0, 255, 0))
    out = mirror_v(img)
    assert out.getpixel((0, 3)) == (0, 255, 0)

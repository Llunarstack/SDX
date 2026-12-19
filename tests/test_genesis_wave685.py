"""Genesis wave 685: mirror_h."""

from __future__ import annotations

from PIL import Image
from utils.generation.mirror_h import mirror_h


def test_mirror_h():
    img = Image.new("RGB", (4, 2), (0, 0, 0))
    img.putpixel((0, 0), (255, 0, 0))
    out = mirror_h(img)
    assert out.getpixel((3, 0)) == (255, 0, 0)

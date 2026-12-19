"""Genesis wave 597: comic_ink."""

from __future__ import annotations

from PIL import Image
from utils.generation.comic_ink import comic_ink


def test_comic_ink():
    img = Image.new("RGB", (24, 24), (200, 150, 100))
    out = comic_ink(img, bits=3)
    assert out.size == img.size

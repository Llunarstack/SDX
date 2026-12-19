"""Genesis wave 55: comic ink."""

from __future__ import annotations

from PIL import Image
from utils.generation.comic_ink import comic_ink


def test_comic_ink():
    img = Image.new("RGB", (48, 48), (200, 180, 160))
    img.paste((80, 100, 180), (10, 10, 30, 30))
    out = comic_ink(img)
    assert out.size == img.size

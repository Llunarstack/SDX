"""Genesis wave 139: letterbox fit."""

from __future__ import annotations

from PIL import Image
from utils.generation.letterbox import letterbox


def test_letterbox_pads_without_crop():
    img = Image.new("RGB", (40, 20), (255, 0, 0))
    out = letterbox(img, 40, 40, fill=(0, 0, 0))
    assert out.size == (40, 40)
    # center row should keep red; top pad black
    assert out.getpixel((20, 20)) == (255, 0, 0)
    assert out.getpixel((20, 0)) == (0, 0, 0)

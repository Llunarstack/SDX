"""Genesis wave 584: xray_look."""

from __future__ import annotations

from PIL import Image
from utils.generation.xray_look import xray_look


def test_xray_look():
    img = Image.new("RGB", (8, 8), (200, 200, 200))
    out = xray_look(img)
    assert out.getpixel((0, 0))[2] >= out.getpixel((0, 0))[0]

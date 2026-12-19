"""Genesis wave 732: paste_center."""

from __future__ import annotations

from PIL import Image
from utils.generation.paste_center import paste_center


def test_paste_center():
    base = Image.new("RGB", (20, 20), (0, 0, 0))
    ov = Image.new("RGB", (4, 4), (255, 0, 0))
    out = paste_center(base, ov)
    assert out.getpixel((10, 10))[0] == 255

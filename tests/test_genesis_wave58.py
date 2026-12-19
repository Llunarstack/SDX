"""Genesis wave 58: CRT scanlines, light leak."""

from __future__ import annotations

from PIL import Image
from utils.generation.crt_scanlines import crt_scanlines
from utils.generation.light_leak import light_leak


def test_crt_leak():
    img = Image.new("RGB", (40, 40), (80, 80, 90))
    assert crt_scanlines(img).size == img.size
    leak = light_leak(img, side="left")
    assert leak.getpixel((1, 20))[0] >= img.getpixel((1, 20))[0]

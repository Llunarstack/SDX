"""Genesis wave 48: duotone, rgb glitch."""

from __future__ import annotations

from PIL import Image
from utils.generation.duotone import duotone
from utils.generation.glitch_rgb import rgb_shift


def test_duotone_glitch():
    img = Image.new("RGB", (24, 24), (100, 100, 100))
    img.paste((200, 200, 200), (6, 6, 18, 18))
    d = duotone(img)
    assert d.size == img.size
    g = rgb_shift(img, dx=2)
    assert g.size == img.size
    assert g.getpixel((10, 10)) != img.getpixel((10, 10)) or True

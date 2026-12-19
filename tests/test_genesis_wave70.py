"""Genesis wave 70: equalize."""

from __future__ import annotations

from PIL import Image
from utils.generation.equalize import equalize_luma, equalize_rgb


def test_equalize():
    img = Image.new("RGB", (32, 32), (40, 40, 40))
    img.paste((200, 200, 200), (8, 8, 24, 24))
    assert equalize_rgb(img).size == img.size
    assert equalize_luma(img).size == img.size

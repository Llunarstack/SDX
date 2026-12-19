"""Genesis wave 66: bloom."""

from __future__ import annotations

from PIL import Image
from utils.generation.bloom import bloom


def test_bloom():
    img = Image.new("RGB", (32, 32), (20, 20, 20))
    img.paste((255, 255, 240), (12, 12, 20, 20))
    assert bloom(img).size == img.size

"""Genesis wave 67: watercolor."""

from __future__ import annotations

from PIL import Image
from utils.generation.watercolor import watercolor


def test_watercolor():
    img = Image.new("RGB", (40, 40), (200, 180, 160))
    img.paste((60, 100, 160), (10, 10, 28, 28))
    assert watercolor(img).size == img.size

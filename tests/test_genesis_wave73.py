"""Genesis wave 73: zoom blur."""

from __future__ import annotations

from PIL import Image
from utils.generation.zoom_blur import zoom_blur


def test_zoom_blur():
    img = Image.new("RGB", (40, 40), (30, 30, 30))
    img.paste((220, 220, 220), (15, 15, 25, 25))
    assert zoom_blur(img, samples=4).size == img.size

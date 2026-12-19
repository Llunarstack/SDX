"""Genesis wave 152: dominant colors."""

from __future__ import annotations

from PIL import Image, ImageDraw
from utils.generation.dominant_colors import dominant_colors, palette_hex


def test_dominant_colors():
    img = Image.new("RGB", (40, 40), (0, 0, 255))
    draw = ImageDraw.Draw(img)
    draw.rectangle([0, 0, 20, 40], fill=(255, 0, 0))
    colors = dominant_colors(img, k=3)
    assert len(colors) >= 2
    hexes = palette_hex(colors)
    assert all(h.startswith("#") and len(h) == 7 for h in hexes)

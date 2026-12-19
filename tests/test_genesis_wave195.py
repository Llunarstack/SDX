"""Genesis wave 195: glow mask."""

from __future__ import annotations

from PIL import Image, ImageDraw
from utils.generation.glow_mask import glow_mask


def test_glow_mask():
    m = Image.new("L", (32, 32), 0)
    ImageDraw.Draw(m).ellipse([12, 12, 20, 20], fill=255)
    g = glow_mask(m, radius=2, passes=2)
    assert g.mode == "L" and g.getpixel((16, 16)) > 0

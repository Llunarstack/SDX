"""Genesis wave 170: RGBA layer stack composite."""

from __future__ import annotations

from PIL import Image
from utils.generation.alpha_composite_stack import composite_stack


def test_composite_stack():
    bg = Image.new("RGBA", (16, 16), (255, 0, 0, 255))
    fg = Image.new("RGBA", (16, 16), (0, 0, 0, 0))
    fg.putpixel((8, 8), (0, 255, 0, 255))
    out = composite_stack([bg, fg])
    assert out.getpixel((0, 0))[:3] == (255, 0, 0)
    assert out.getpixel((8, 8))[:3] == (0, 255, 0)

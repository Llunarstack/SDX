"""Genesis wave 392: src_over."""

from __future__ import annotations

from PIL import Image
from utils.generation.src_over import src_over


def test_src_over():
    bg = Image.new("RGBA", (4, 4), (255, 0, 0, 255))
    fg = Image.new("RGBA", (4, 4), (0, 0, 0, 0))
    fg.putpixel((1, 1), (0, 255, 0, 255))
    out = src_over(bg, fg)
    assert out.getpixel((1, 1))[:3] == (0, 255, 0)
    assert out.getpixel((0, 0))[:3] == (255, 0, 0)

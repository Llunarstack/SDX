"""Genesis wave 398: src_atop."""

from __future__ import annotations

from PIL import Image
from utils.generation.src_atop import src_atop


def test_src_atop():
    base = Image.new("RGBA", (4, 4), (255, 0, 0, 255))
    over = Image.new("RGBA", (4, 4), (0, 255, 0, 255))
    out = src_atop(base, over)
    assert out.getpixel((0, 0))[:3] == (0, 255, 0)

"""Genesis wave 406: src_in."""

from __future__ import annotations

from PIL import Image
from utils.generation.src_in import src_in


def test_src_in():
    base = Image.new("RGBA", (4, 4), (255, 0, 0, 255))
    over = Image.new("RGBA", (4, 4), (0, 255, 0, 255))
    out = src_in(base, over)
    assert out.getpixel((0, 0))[:3] == (0, 255, 0)

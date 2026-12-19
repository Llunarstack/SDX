"""Genesis wave 409: src_out."""

from __future__ import annotations

from PIL import Image
from utils.generation.src_out import src_out


def test_src_out():
    base = Image.new("RGBA", (4, 4), (255, 0, 0, 0))
    over = Image.new("RGBA", (4, 4), (0, 255, 0, 255))
    out = src_out(base, over)
    assert out.getpixel((0, 0))[:3] == (0, 255, 0)

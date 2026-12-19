"""Genesis wave 415: dst_out."""

from __future__ import annotations

from PIL import Image
from utils.generation.dst_out import dst_out


def test_dst_out():
    base = Image.new("RGBA", (4, 4), (255, 0, 0, 255))
    over = Image.new("RGBA", (4, 4), (0, 0, 0, 0))
    assert dst_out(base, over).mode == "RGBA"

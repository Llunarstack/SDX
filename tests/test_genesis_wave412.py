"""Genesis wave 412: dst_in."""

from __future__ import annotations

from PIL import Image
from utils.generation.dst_in import dst_in


def test_dst_in():
    base = Image.new("RGBA", (4, 4), (255, 0, 0, 255))
    over = Image.new("RGBA", (4, 4), (0, 255, 0, 255))
    assert dst_in(base, over).mode == "RGBA"

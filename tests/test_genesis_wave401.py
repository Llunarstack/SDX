"""Genesis wave 401: dst_atop."""

from __future__ import annotations

from PIL import Image
from utils.generation.dst_atop import dst_atop


def test_dst_atop():
    base = Image.new("RGBA", (4, 4), (255, 0, 0, 255))
    over = Image.new("RGBA", (4, 4), (0, 255, 0, 128))
    assert dst_atop(base, over).mode == "RGBA"

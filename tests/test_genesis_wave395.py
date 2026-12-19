"""Genesis wave 395: dst_over."""

from __future__ import annotations

from PIL import Image
from utils.generation.dst_over import dst_over


def test_dst_over():
    base = Image.new("RGBA", (4, 4), (255, 0, 0, 128))
    under = Image.new("RGBA", (4, 4), (0, 255, 0, 255))
    out = dst_over(base, under)
    assert out.mode == "RGBA"

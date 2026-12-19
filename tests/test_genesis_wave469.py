"""Genesis wave 469: edge_detect."""

from __future__ import annotations

from PIL import Image
from utils.generation.edge_detect import edge_detect


def test_edge_detect():
    img = Image.new("RGB", (16, 16), (0, 0, 0))
    for i in range(16):
        img.putpixel((i, 8), (255, 255, 255))
    out = edge_detect(img)
    assert out.size == (16, 16)

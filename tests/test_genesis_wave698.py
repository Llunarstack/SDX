"""Genesis wave 698: pad_edge."""

from __future__ import annotations

from PIL import Image
from utils.generation.pad_edge import pad_edge


def test_pad_edge():
    img = Image.new("RGB", (10, 10), (5, 6, 7))
    out = pad_edge(img, pad=4)
    assert out.size == (18, 18)

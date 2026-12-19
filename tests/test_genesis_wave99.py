"""Genesis wave 99: pad to square."""

from __future__ import annotations

from PIL import Image
from utils.generation.pad_to_square import pad_to_square


def test_pad_square():
    img = Image.new("RGB", (30, 10), (1, 2, 3))
    out = pad_to_square(img)
    assert out.size == (30, 30)

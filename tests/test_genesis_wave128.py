"""Genesis wave 128: resize_max."""

from __future__ import annotations

from PIL import Image
from utils.generation.resize_max import resize_max


def test_resize_max():
    img = Image.new("RGB", (200, 100), (0, 0, 0))
    out = resize_max(img, 100)
    assert max(out.size) == 100

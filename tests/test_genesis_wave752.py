"""Genesis wave 752: aspect_pad."""

from __future__ import annotations

from PIL import Image
from utils.generation.aspect_pad import aspect_pad


def test_aspect_pad():
    img = Image.new("RGB", (100, 50), (1, 2, 3))
    out = aspect_pad(img, 1.0)
    assert out.size[0] == out.size[1]

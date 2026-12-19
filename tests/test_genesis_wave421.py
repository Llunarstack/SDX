"""Genesis wave 421: dst."""

from __future__ import annotations

from PIL import Image
from utils.generation.dst import dst


def test_dst():
    base = Image.new("RGB", (2, 2), (1, 2, 3))
    assert dst(base).getpixel((0, 0))[:3] == (1, 2, 3)

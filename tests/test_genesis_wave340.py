"""Genesis wave 340: soft burn."""

from __future__ import annotations

from PIL import Image
from utils.generation.soft_burn import soft_burn


def test_soft_burn():
    a = Image.new("RGB", (2, 2), (128, 128, 128))
    b = Image.new("RGB", (2, 2), (64, 64, 64))
    assert soft_burn(a, b).size == (2, 2)

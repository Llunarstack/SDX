"""Genesis wave 338: soft dodge."""

from __future__ import annotations

from PIL import Image
from utils.generation.soft_dodge import soft_dodge


def test_soft_dodge():
    a = Image.new("RGB", (2, 2), (128, 128, 128))
    b = Image.new("RGB", (2, 2), (64, 64, 64))
    assert soft_dodge(a, b).size == (2, 2)

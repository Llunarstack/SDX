"""Genesis wave 345: hard dodge."""

from __future__ import annotations

from PIL import Image
from utils.generation.hard_dodge import hard_dodge


def test_hard_dodge():
    a = Image.new("RGB", (2, 2), (100, 100, 100))
    b = Image.new("RGB", (2, 2), (100, 100, 100))
    assert hard_dodge(a, b).size == (2, 2)

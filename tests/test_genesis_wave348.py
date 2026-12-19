"""Genesis wave 348: hard burn."""

from __future__ import annotations

from PIL import Image
from utils.generation.hard_burn import hard_burn


def test_hard_burn():
    a = Image.new("RGB", (2, 2), (200, 200, 200))
    b = Image.new("RGB", (2, 2), (100, 100, 100))
    assert hard_burn(a, b).size == (2, 2)

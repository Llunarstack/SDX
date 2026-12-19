"""Genesis wave 432: plus lighter."""

from __future__ import annotations

from PIL import Image
from utils.generation.plus_lighter import plus_lighter


def test_plus_lighter():
    a = Image.new("RGB", (2, 2), (100, 100, 100))
    b = Image.new("RGB", (2, 2), (50, 50, 50))
    assert plus_lighter(a, b).size == (2, 2)

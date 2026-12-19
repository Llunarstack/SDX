"""Genesis wave 115: solid canvas."""

from __future__ import annotations

from utils.generation.solid import solid


def test_solid():
    img = solid((16, 9), (1, 2, 3))
    assert img.size == (16, 9) and img.getpixel((0, 0)) == (1, 2, 3)

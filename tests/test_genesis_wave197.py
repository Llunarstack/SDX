"""Genesis wave 197: checkerboard plate."""

from __future__ import annotations

from utils.generation.checker_board import checkerboard


def test_checkerboard():
    img = checkerboard(16, 16, cell=8)
    assert img.getpixel((0, 0)) == (240, 240, 240)
    assert img.getpixel((8, 0)) == (40, 40, 40)

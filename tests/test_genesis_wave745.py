"""Genesis wave 745: checker_overlay."""

from __future__ import annotations

from PIL import Image
from utils.generation.checker_overlay import checker_overlay


def test_checker_overlay():
    img = Image.new("RGBA", (16, 16), (255, 0, 0, 200))
    out = checker_overlay(img, cell=4)
    assert out.mode == "RGB"
    assert out.size == (16, 16)

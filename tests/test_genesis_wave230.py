"""Genesis wave 230: stack h/v."""

from __future__ import annotations

from PIL import Image
from utils.generation.stack_h import stack_h, stack_v


def test_stack():
    a = Image.new("RGB", (10, 8), (1, 0, 0))
    b = Image.new("RGB", (12, 6), (0, 1, 0))
    assert stack_h([a, b], gap=2).size == (24, 8)
    assert stack_v([a, b], gap=1).size == (12, 15)

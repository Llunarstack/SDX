"""Genesis wave 737: stack_v."""

from __future__ import annotations

from PIL import Image
from utils.generation.stack_v import stack_v


def test_stack_v():
    a = Image.new("RGB", (10, 5), (1, 0, 0))
    b = Image.new("RGB", (10, 5), (0, 1, 0))
    out = stack_v(a, b)
    assert out.size == (10, 10)

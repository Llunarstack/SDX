"""Genesis wave 105: stack blend."""

from __future__ import annotations

from PIL import Image
from utils.generation.stack_blend import blend


def test_blend_modes():
    a = Image.new("RGB", (8, 8), (200, 200, 200))
    b = Image.new("RGB", (8, 8), (100, 50, 50))
    for mode in ("normal", "multiply", "screen", "overlay"):
        assert blend(a, b, mode=mode, opacity=0.8).size == a.size

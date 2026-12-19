"""Genesis wave 389: clear blend."""

from __future__ import annotations

from PIL import Image
from utils.generation.clear_blend import clear_blend


def test_clear_blend():
    base = Image.new("RGB", (3, 3), (1, 2, 3))
    out = clear_blend(base)
    assert out.mode == "RGBA" and out.getpixel((0, 0))[3] == 0

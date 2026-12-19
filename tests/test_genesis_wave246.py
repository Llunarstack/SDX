"""Genesis wave 246: overlay blend."""

from __future__ import annotations

from PIL import Image
from utils.generation.overlay_blend import overlay_blend


def test_overlay_blend():
    a = Image.new("RGB", (4, 4), (64, 64, 64))
    b = Image.new("RGB", (4, 4), (200, 200, 200))
    out = overlay_blend(a, b)
    assert out.size == (4, 4)

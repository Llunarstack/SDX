"""Genesis wave 728: ensure_rgb bg."""

from __future__ import annotations

from PIL import Image
from utils.generation.ensure_rgb import ensure_rgb


def test_ensure_rgb_bg():
    rgba = Image.new("RGBA", (4, 4), (255, 0, 0, 128))
    out = ensure_rgb(rgba, bg=(0, 0, 0))
    assert out.mode == "RGB"
    assert out.getpixel((0, 0))[0] > 0

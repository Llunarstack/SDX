"""Genesis wave 107: ensure rgb."""

from __future__ import annotations

from PIL import Image
from utils.generation.ensure_rgb import ensure_rgb


def test_ensure_rgb():
    rgba = Image.new("RGBA", (8, 8), (255, 0, 0, 128))
    out = ensure_rgb(rgba, bg=(0, 0, 0))
    assert out.mode == "RGB"
    assert out.getpixel((0, 0))[0] > 100

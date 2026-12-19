"""Genesis wave 719: rgba_to_rgb."""

from __future__ import annotations

from PIL import Image
from utils.generation.rgba_to_rgb import rgba_to_rgb


def test_rgba_to_rgb():
    img = Image.new("RGBA", (4, 4), (255, 0, 0, 128))
    out = rgba_to_rgb(img, background=(0, 0, 0))
    assert out.mode == "RGB"
    assert out.getpixel((0, 0))[0] > 0

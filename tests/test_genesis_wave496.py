"""Genesis wave 496: motion_blur."""

from __future__ import annotations

from PIL import Image
from utils.generation.motion_blur import motion_blur


def test_motion_blur():
    img = Image.new("RGB", (24, 24), (0, 0, 0))
    img.putpixel((12, 12), (255, 255, 255))
    out = motion_blur(img, length=5, angle_deg=0.0)
    assert out.size == img.size

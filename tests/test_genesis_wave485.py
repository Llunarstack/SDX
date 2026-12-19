"""Genesis wave 485: duotone."""

from __future__ import annotations

from PIL import Image
from utils.generation.duotone import duotone


def test_duotone():
    img = Image.new("RGB", (4, 4), (128, 128, 128))
    out = duotone(img, shadow=(0, 0, 0), highlight=(255, 255, 255))
    assert out.getpixel((0, 0))[0] in range(120, 140)

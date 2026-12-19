"""Genesis wave 551: infrared_look."""

from __future__ import annotations

from PIL import Image
from utils.generation.infrared_look import infrared_look


def test_infrared_look():
    img = Image.new("RGB", (8, 8), (50, 200, 50))
    out = infrared_look(img)
    assert out.getpixel((0, 0))[0] > out.getpixel((0, 0))[2]

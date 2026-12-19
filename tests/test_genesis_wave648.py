"""Genesis wave 648: temperature_tint."""

from __future__ import annotations

from PIL import Image
from utils.generation.temperature_tint import temperature_tint


def test_temperature_tint():
    img = Image.new("RGB", (4, 4), (128, 128, 128))
    warm = temperature_tint(img, temperature=1.0)
    cool = temperature_tint(img, temperature=-1.0)
    assert warm.getpixel((0, 0))[0] > cool.getpixel((0, 0))[0]

"""Genesis wave 477: color_temperature."""

from __future__ import annotations

from PIL import Image
from utils.generation.color_temperature import color_temperature


def test_color_temperature():
    img = Image.new("RGB", (4, 4), (128, 128, 128))
    warm = color_temperature(img, kelvin_delta=1000)
    cool = color_temperature(img, kelvin_delta=-1000)
    assert warm.getpixel((0, 0))[0] > cool.getpixel((0, 0))[0]

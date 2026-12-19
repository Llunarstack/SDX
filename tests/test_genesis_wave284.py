"""Genesis wave 284: pin light."""

from __future__ import annotations

from PIL import Image
from utils.generation.pin_light import pin_light


def test_pin_light():
    a = Image.new("RGB", (2, 2), (100, 100, 100))
    b = Image.new("RGB", (2, 2), (200, 200, 200))
    assert pin_light(a, b).size == (2, 2)

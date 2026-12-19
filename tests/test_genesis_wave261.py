"""Genesis wave 261: soft light."""

from __future__ import annotations

from PIL import Image
from utils.generation.soft_light import soft_light


def test_soft_light():
    a = Image.new("RGB", (4, 4), (100, 100, 100))
    b = Image.new("RGB", (4, 4), (180, 180, 180))
    assert soft_light(a, b).size == (4, 4)

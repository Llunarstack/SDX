"""Genesis wave 342: linear light."""

from __future__ import annotations

from PIL import Image
from utils.generation.linear_light import linear_light


def test_linear_light():
    a = Image.new("RGB", (2, 2), (128, 128, 128))
    b = Image.new("RGB", (2, 2), (128, 128, 128))
    assert linear_light(a, b).size == (2, 2)

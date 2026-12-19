"""Genesis wave 258: hard light."""

from __future__ import annotations

from PIL import Image
from utils.generation.hard_light import hard_light


def test_hard_light():
    a = Image.new("RGB", (4, 4), (64, 64, 64))
    b = Image.new("RGB", (4, 4), (200, 200, 200))
    assert hard_light(a, b).size == (4, 4)

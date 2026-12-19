"""Genesis wave 281: vivid light."""

from __future__ import annotations

from PIL import Image
from utils.generation.vivid_light import vivid_light


def test_vivid_light():
    a = Image.new("RGB", (4, 4), (100, 100, 100))
    b = Image.new("RGB", (4, 4), (200, 200, 200))
    assert vivid_light(a, b).size == (4, 4)

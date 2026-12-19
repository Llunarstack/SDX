"""Genesis wave 579: thermal_look."""

from __future__ import annotations

from PIL import Image
from utils.generation.thermal_look import thermal_look


def test_thermal_look():
    img = Image.new("RGB", (8, 8), (200, 200, 200))
    out = thermal_look(img)
    assert out.size == img.size

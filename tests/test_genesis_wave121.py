"""Genesis wave 121: mean color."""

from __future__ import annotations

from PIL import Image
from utils.generation.mean_color import mean_color


def test_mean_color():
    img = Image.new("RGB", (10, 10), (100, 150, 200))
    assert mean_color(img) == (100, 150, 200)

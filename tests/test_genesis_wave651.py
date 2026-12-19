"""Genesis wave 651: exposure."""

from __future__ import annotations

from PIL import Image
from utils.generation.exposure import exposure


def test_exposure():
    img = Image.new("RGB", (4, 4), (100, 100, 100))
    out = exposure(img, stops=1.0)
    assert out.getpixel((0, 0))[0] == 200

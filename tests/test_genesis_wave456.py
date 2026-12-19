"""Genesis wave 456: curves_lut."""

from __future__ import annotations

import numpy as np
from PIL import Image
from utils.generation.curves_lut import curves_lut


def test_curves_lut():
    lut = np.arange(256, dtype=np.uint8)[::-1]
    img = Image.new("RGB", (2, 2), (10, 10, 10))
    out = curves_lut(img, lut)
    assert out.getpixel((0, 0)) == (245, 245, 245)

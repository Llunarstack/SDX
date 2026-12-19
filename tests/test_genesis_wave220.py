"""Genesis wave 220: auto contrast."""

from __future__ import annotations

from PIL import Image
from utils.generation.auto_contrast import auto_contrast


def test_auto_contrast():
    img = Image.new("RGB", (16, 16), (40, 40, 40))
    img.putpixel((0, 0), (80, 80, 80))
    out = auto_contrast(img, cutoff=0.0)
    # max channel should stretch toward 255
    assert max(out.getpixel((0, 0))) > 200

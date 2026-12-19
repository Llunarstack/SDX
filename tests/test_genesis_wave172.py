"""Genesis wave 172: EXIF strip."""

from __future__ import annotations

from PIL import Image
from utils.generation.exif_strip import strip_exif


def test_strip_exif():
    img = Image.new("RGB", (4, 4), (1, 2, 3))
    img.info["comment"] = "secret"
    clean = strip_exif(img)
    assert "comment" not in clean.info
    assert clean.getpixel((0, 0)) == (1, 2, 3)

"""Genesis wave 450: halftone_dots."""

from __future__ import annotations

from PIL import Image
from utils.generation.halftone_dots import halftone_dots


def test_halftone_dots():
    img = Image.new("RGB", (24, 24), (180, 180, 180))
    out = halftone_dots(img, cell=4)
    assert out.size == (24, 24)

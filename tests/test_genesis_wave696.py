"""Genesis wave 696: fit_width/fit_height."""

from __future__ import annotations

from PIL import Image
from utils.generation.fit_height import fit_height
from utils.generation.fit_width import fit_width


def test_fit_width_height():
    img = Image.new("RGB", (100, 50), (0, 0, 0))
    assert fit_width(img, 50).size == (50, 25)
    assert fit_height(img, 25).size == (50, 25)

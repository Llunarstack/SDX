"""Genesis wave 101: aspect fit."""

from __future__ import annotations

from PIL import Image
from utils.generation.aspect_fit import fit_aspect


def test_fit_aspect():
    img = Image.new("RGB", (40, 20), (10, 10, 10))
    padded = fit_aspect(img, width=40, height=40, mode="pad")
    assert padded.size == (40, 40)
    cropped = fit_aspect(img, width=20, height=20, mode="crop")
    assert cropped.size == (20, 20)

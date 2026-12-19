"""Genesis wave 208: contain/cover fit."""

from __future__ import annotations

from PIL import Image
from utils.generation.fit_contain import contain, cover, fit_image


def test_fit_contain():
    assert contain((100, 50), (50, 50)).size[0] == 50
    assert cover((100, 50), (50, 50)).size[1] == 50
    img = Image.new("RGB", (40, 20), (1, 2, 3))
    out = fit_image(img, (30, 30), mode="contain")
    assert out.size == (30, 30)

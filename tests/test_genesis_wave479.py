"""Genesis wave 479: film_grain."""

from __future__ import annotations

from PIL import Image
from utils.generation.film_grain import film_grain


def test_film_grain():
    img = Image.new("RGB", (16, 16), (128, 128, 128))
    out = film_grain(img, amount=5.0, seed=1)
    assert out.size == img.size

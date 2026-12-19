"""Genesis wave 665: gamma_correct."""

from __future__ import annotations

from PIL import Image
from utils.generation.gamma_correct import gamma_correct


def test_gamma_correct():
    img = Image.new("RGB", (4, 4), (128, 128, 128))
    out = gamma_correct(img, gamma=2.2)
    assert out.size == img.size

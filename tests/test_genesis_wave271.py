"""Genesis wave 271: grain overlay."""

from __future__ import annotations

from PIL import Image
from utils.generation.grain_overlay import grain_overlay


def test_grain_overlay():
    img = Image.new("RGB", (16, 16), (80, 80, 80))
    out = grain_overlay(img, sigma=20, seed=1, mix=0.5)
    assert out.size == img.size and out.tobytes() != img.tobytes()

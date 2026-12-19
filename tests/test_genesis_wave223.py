"""Genesis wave 223: Gaussian noise."""

from __future__ import annotations

from PIL import Image
from utils.generation.gaussian_noise import add_gaussian_noise


def test_gaussian_noise():
    img = Image.new("RGB", (16, 16), (128, 128, 128))
    a = add_gaussian_noise(img, sigma=20, seed=1)
    b = add_gaussian_noise(img, sigma=20, seed=1)
    c = add_gaussian_noise(img, sigma=20, seed=2)
    assert a.tobytes() == b.tobytes()
    assert a.tobytes() != c.tobytes()

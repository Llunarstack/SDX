"""Genesis wave 620: orton."""

from __future__ import annotations

from PIL import Image
from utils.generation.orton import orton


def test_orton():
    img = Image.new("RGB", (16, 16), (120, 120, 120))
    out = orton(img, radius=2.0, amount=0.5)
    assert out.size == img.size

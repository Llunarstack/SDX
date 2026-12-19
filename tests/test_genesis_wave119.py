"""Genesis wave 119: size_of."""

from __future__ import annotations

from PIL import Image
from utils.generation.size_of import size_of


def test_size_of():
    assert size_of(Image.new("RGB", (10, 20))) == {"width": 10, "height": 20, "pixels": 200}

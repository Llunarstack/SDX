"""Genesis wave 65: pencil sketch."""

from __future__ import annotations

from PIL import Image
from utils.generation.pencil_sketch import pencil_sketch


def test_pencil():
    img = Image.new("RGB", (40, 40), (180, 180, 180))
    img.paste((40, 40, 40), (8, 8, 28, 28))
    assert pencil_sketch(img).size == img.size

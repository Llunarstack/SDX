"""Genesis wave 772: orientation helpers."""

from __future__ import annotations

from PIL import Image
from utils.generation.is_landscape import is_landscape
from utils.generation.is_portrait import is_portrait
from utils.generation.is_square import is_square


def test_orientation():
    assert is_landscape(Image.new("RGB", (10, 5))) is True
    assert is_portrait(Image.new("RGB", (5, 10))) is True
    assert is_square(Image.new("RGB", (8, 8))) is True

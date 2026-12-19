"""Genesis wave 301: phoenix blend."""

from __future__ import annotations

from PIL import Image
from utils.generation.phoenix_blend import phoenix_blend


def test_phoenix_blend():
    a = Image.new("RGB", (2, 2), (100, 100, 100))
    b = Image.new("RGB", (2, 2), (200, 200, 200))
    assert phoenix_blend(a, b).size == (2, 2)

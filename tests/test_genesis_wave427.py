"""Genesis wave 427: plus darker."""

from __future__ import annotations

from PIL import Image
from utils.generation.plus_darker import plus_darker


def test_plus_darker():
    a = Image.new("RGB", (2, 2), (200, 200, 200))
    b = Image.new("RGB", (2, 2), (200, 200, 200))
    assert plus_darker(a, b).size == (2, 2)

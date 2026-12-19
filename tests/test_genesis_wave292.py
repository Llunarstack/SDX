"""Genesis wave 292: negation blend."""

from __future__ import annotations

from PIL import Image
from utils.generation.negation_blend import negation_blend


def test_negation_blend():
    a = Image.new("RGB", (2, 2), (100, 0, 0))
    b = Image.new("RGB", (2, 2), (50, 0, 0))
    assert negation_blend(a, b).size == (2, 2)

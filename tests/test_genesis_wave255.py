"""Genesis wave 255: color dodge/burn."""

from __future__ import annotations

from PIL import Image
from utils.generation.color_burn import color_burn
from utils.generation.color_dodge import color_dodge


def test_dodge_burn():
    a = Image.new("RGB", (2, 2), (128, 128, 128))
    b = Image.new("RGB", (2, 2), (128, 128, 128))
    assert color_dodge(a, b).size == (2, 2)
    assert color_burn(a, b).size == (2, 2)

"""Genesis wave 754: safe_mode."""

from __future__ import annotations

from PIL import Image
from utils.generation.safe_mode import safe_mode


def test_safe_mode():
    assert safe_mode(Image.new("L", (4, 4), 128)).mode == "RGB"

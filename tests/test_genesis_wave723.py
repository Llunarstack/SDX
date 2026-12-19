"""Genesis wave 723: ensure_rgba."""

from __future__ import annotations

from PIL import Image
from utils.generation.ensure_rgba import ensure_rgba


def test_ensure_rgba():
    assert ensure_rgba(Image.new("RGB", (2, 2))).mode == "RGBA"

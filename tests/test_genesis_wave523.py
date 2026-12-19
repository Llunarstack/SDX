"""Genesis wave 523: ascii_art."""

from __future__ import annotations

from PIL import Image
from utils.generation.ascii_art import ascii_art


def test_ascii_art():
    img = Image.new("RGB", (40, 20), (128, 128, 128))
    text = ascii_art(img, width=20)
    assert len(text.splitlines()) >= 1

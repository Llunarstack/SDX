"""Genesis wave 287: new look presets grainy/mono."""

from __future__ import annotations

from PIL import Image
from utils.generation.look_stack import apply_look, list_looks


def test_new_looks():
    assert "grainy" in list_looks() and "mono" in list_looks()
    img = Image.new("RGB", (16, 16), (200, 40, 40))
    mono = apply_look(img, "mono")
    r, g, b = mono.getpixel((0, 0))
    assert r == g == b
    grainy = apply_look(img, "grainy")
    assert grainy.size == img.size

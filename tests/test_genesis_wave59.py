"""Genesis wave 59: look stack."""

from __future__ import annotations

from PIL import Image
from utils.generation.look_stack import apply_look, list_looks


def test_looks():
    img = Image.new("RGB", (32, 32), (90, 90, 100))
    img.paste((240, 240, 220), (10, 10, 18, 18))
    assert "cinema" in list_looks()
    for name in ("cinema", "cross", "duo", "neon", "leak", "crt"):
        assert apply_look(img, name).size == img.size

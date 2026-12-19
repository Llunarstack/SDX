"""Genesis wave 766: strip_alpha."""

from __future__ import annotations

from PIL import Image
from utils.generation.strip_alpha import strip_alpha


def test_strip_alpha():
    img = Image.new("RGBA", (2, 2), (10, 20, 30, 128))
    out = strip_alpha(img)
    assert out.mode == "RGB"

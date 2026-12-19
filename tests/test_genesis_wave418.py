"""Genesis wave 418: src."""

from __future__ import annotations

from PIL import Image
from utils.generation.src import src


def test_src():
    base = Image.new("RGBA", (4, 4), (255, 0, 0, 255))
    over = Image.new("RGBA", (4, 4), (0, 255, 0, 128))
    assert src(base, over).getpixel((0, 0))[:3] == (0, 255, 0)

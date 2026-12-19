"""Genesis wave 192: RGBA split/join."""

from __future__ import annotations

from PIL import Image
from utils.generation.rgba_split import join_rgba, split_rgba


def test_rgba_split_join():
    img = Image.new("RGBA", (4, 4), (10, 20, 30, 200))
    r, g, b, a = split_rgba(img)
    out = join_rgba(r, g, b, a)
    assert out.getpixel((0, 0)) == (10, 20, 30, 200)

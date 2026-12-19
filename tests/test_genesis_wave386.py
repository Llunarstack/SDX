"""Genesis wave 386: behind blend."""

from __future__ import annotations

from PIL import Image
from utils.generation.behind_blend import behind_blend


def test_behind_blend():
    base = Image.new("RGBA", (4, 4), (255, 0, 0, 0))
    over = Image.new("RGBA", (4, 4), (0, 255, 0, 255))
    out = behind_blend(base, over)
    assert out.getpixel((0, 0))[:3] == (0, 255, 0)

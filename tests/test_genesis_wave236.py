"""Genesis wave 236: scale alpha."""

from __future__ import annotations

from PIL import Image
from utils.generation.scale_alpha import scale_alpha


def test_scale_alpha():
    img = Image.new("RGBA", (2, 2), (10, 20, 30, 200))
    out = scale_alpha(img, factor=0.5)
    assert out.getpixel((0, 0))[3] == 100

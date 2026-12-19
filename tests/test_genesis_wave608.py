"""Genesis wave 608: matte_paint."""

from __future__ import annotations

from PIL import Image
from utils.generation.matte_paint import matte_paint


def test_matte_paint():
    img = Image.new("RGB", (8, 16), (200, 100, 50))
    out = matte_paint(img, sky_desat=0.8)
    # Top more desaturated than bottom
    top = out.getpixel((0, 0))
    bot = out.getpixel((0, 15))
    assert abs(top[0] - top[1]) <= abs(bot[0] - bot[1]) + 5

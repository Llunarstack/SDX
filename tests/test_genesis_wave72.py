"""Genesis wave 72: invert, clock stamp."""

from __future__ import annotations

from PIL import Image
from utils.generation.invert import invert, invert_luma_keep_chroma
from utils.world.clock_stamp import Clock


def test_invert_clock():
    img = Image.new("RGB", (8, 8), (10, 20, 30))
    assert invert(img).getpixel((0, 0)) == (245, 235, 225)
    assert invert_luma_keep_chroma(img).size == img.size
    c = Clock(_now=0.0)
    assert c.stamp_iso().startswith("1970-")

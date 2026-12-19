"""Genesis wave 673: channel_scale."""

from __future__ import annotations

from PIL import Image
from utils.generation.channel_scale import channel_scale


def test_channel_scale():
    img = Image.new("RGB", (2, 2), (100, 100, 100))
    out = channel_scale(img, r=1.5, g=1.0, b=0.5)
    assert out.getpixel((0, 0)) == (150, 100, 50)

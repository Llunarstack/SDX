"""Genesis wave 474: channel_shift."""

from __future__ import annotations

from PIL import Image
from utils.generation.channel_shift import channel_shift


def test_channel_shift():
    img = Image.new("RGB", (10, 10), (100, 150, 200))
    out = channel_shift(img, r=(1, 0), b=(-1, 0))
    assert out.size == img.size

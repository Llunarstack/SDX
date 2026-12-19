"""Genesis wave 79: frame lerp."""

from __future__ import annotations

from PIL import Image
from utils.generation.frame_interpolate import lerp_frames


def test_lerp():
    a = Image.new("RGB", (16, 16), (0, 0, 0))
    b = Image.new("RGB", (16, 16), (255, 255, 255))
    mids = lerp_frames(a, b, n=2)
    assert len(mids) == 2
    mid = mids[0].getpixel((8, 8))
    assert 40 < mid[0] < 200

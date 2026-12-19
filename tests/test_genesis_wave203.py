"""Genesis wave 203: frame blend."""

from __future__ import annotations

from PIL import Image
from pipelines.video.frame_blend import blend_frames


def test_blend_frames():
    a = Image.new("RGB", (8, 8), (0, 0, 0))
    b = Image.new("RGB", (8, 8), (100, 0, 0))
    out = blend_frames(a, b, alpha=0.5)
    assert out.getpixel((0, 0)) == (50, 0, 0)

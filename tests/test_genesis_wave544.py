"""Genesis wave 544: diff_frame."""

from __future__ import annotations

from PIL import Image
from pipelines.video.diff_frame import diff_frame


def test_diff_frame():
    a = Image.new("RGB", (4, 4), (100, 0, 0))
    b = Image.new("RGB", (4, 4), (50, 0, 0))
    out = diff_frame(a, b)
    assert out.getpixel((0, 0)) == (50, 0, 0)

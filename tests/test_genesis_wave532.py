"""Genesis wave 532: max_frame."""

from __future__ import annotations

from PIL import Image
from pipelines.video.max_frame import max_frame


def test_max_frame():
    a = Image.new("RGB", (2, 2), (10, 0, 0))
    b = Image.new("RGB", (2, 2), (0, 20, 0))
    out = max_frame([a, b])
    assert out.getpixel((0, 0)) == (10, 20, 0)

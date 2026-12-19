"""Genesis wave 556: lighten_stack."""

from __future__ import annotations

from PIL import Image
from pipelines.video.lighten_stack import lighten_stack


def test_lighten_stack():
    a = Image.new("RGB", (2, 2), (10, 0, 0))
    b = Image.new("RGB", (2, 2), (0, 20, 0))
    assert lighten_stack([a, b]).getpixel((0, 0)) == (10, 20, 0)

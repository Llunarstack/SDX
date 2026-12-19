"""Genesis wave 521: checker_blend."""

from __future__ import annotations

from PIL import Image
from pipelines.video.checker_blend import checker_blend


def test_checker_blend():
    a = Image.new("RGB", (16, 16), (0, 0, 0))
    b = Image.new("RGB", (16, 16), (255, 255, 255))
    frames = checker_blend(a, b, steps=4, cell=4)
    assert len(frames) == 4

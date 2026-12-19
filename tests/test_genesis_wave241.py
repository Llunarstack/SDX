"""Genesis wave 241: frame luma curve."""

from __future__ import annotations

from PIL import Image
from pipelines.video.frame_stats import frame_luma_curve


def test_frame_luma_curve():
    frames = [
        Image.new("RGB", (8, 8), (0, 0, 0)),
        Image.new("RGB", (8, 8), (255, 255, 255)),
    ]
    curve = frame_luma_curve(frames)
    assert curve[0] < 1 and curve[1] > 250

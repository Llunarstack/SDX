"""Genesis wave 191: video thumbnail strip."""

from __future__ import annotations

from PIL import Image
from pipelines.video.thumbnail_strip import thumbnail_strip


def test_thumbnail_strip():
    frames = [Image.new("RGB", (40, 20), (i * 20, 0, 0)) for i in range(5)]
    strip = thumbnail_strip(frames, height=20, max_frames=5)
    assert strip.size[1] == 24  # height + 2*gap
    assert strip.size[0] > 40

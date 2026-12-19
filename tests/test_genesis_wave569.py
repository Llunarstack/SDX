"""Genesis wave 569: zoom_frames."""

from __future__ import annotations

from PIL import Image
from pipelines.video.zoom_frames import zoom_frames


def test_zoom_frames():
    frame = Image.new("RGB", (32, 32), (10, 20, 30))
    frames = zoom_frames(frame, steps=4, end_scale=1.4)
    assert len(frames) == 4
    assert frames[0].size == (32, 32)

"""Genesis wave 730: resize_all."""

from __future__ import annotations

from PIL import Image
from pipelines.video.resize_all import resize_all


def test_resize_all():
    frames = [Image.new("RGB", (10, 5)), Image.new("RGB", (8, 8))]
    out = resize_all(frames, (4, 4))
    assert all(f.size == (4, 4) for f in out)

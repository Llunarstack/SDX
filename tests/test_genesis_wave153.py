"""Genesis wave 153: hold-frame detection."""

from __future__ import annotations

from PIL import Image
from pipelines.video.hold_detect import detect_holds


def test_detect_holds():
    a = Image.new("RGB", (16, 16), (5, 5, 5))
    b = Image.new("RGB", (16, 16), (6, 6, 6))
    c = Image.new("RGB", (16, 16), (200, 0, 0))
    spans = detect_holds([a, b, b, c], delta_thresh=5.0, min_len=2)
    assert spans and spans[0].start == 0 and spans[0].end >= 1

"""Genesis wave 173: frame span / timecode."""

from __future__ import annotations

from utils.world.timecode_span import FrameSpan, span_from_seconds


def test_frame_span():
    span = FrameSpan(0, 23, fps=24.0)
    assert span.length == 24
    d = span.to_dict()
    assert d["start_tc"] == "00:00:00:00"
    assert d["end_tc"] == "00:00:00:23"
    s = span_from_seconds(0.0, 1.0, fps=24.0)
    assert s.length == 24

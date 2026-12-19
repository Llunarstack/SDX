"""Genesis wave 143: shot timing / timecode."""

from __future__ import annotations

from utils.world.shot_timing import duration_frames, frame_to_timecode, timecode_to_frame


def test_timecode_roundtrip():
    tc = frame_to_timecode(50, fps=25.0)
    assert str(tc) == "00:00:02:00"
    assert timecode_to_frame(tc) == 50
    assert timecode_to_frame("00:00:02:00", fps=25.0) == 50
    assert duration_frames(1.0, fps=24.0) == 24

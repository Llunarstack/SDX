"""Genesis wave 506: speed_ramp."""

from __future__ import annotations

from pipelines.video.speed_ramp import speed_ramp


def test_speed_ramp():
    out = speed_ramp(list(range(10)), out_len=8, start_speed=0.5, end_speed=2.0)
    assert len(out) == 8

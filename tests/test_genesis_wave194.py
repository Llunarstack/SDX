"""Genesis wave 194: audio timestep schedules."""

from __future__ import annotations

from training.audio_schedule import cosine_t, linear_t


def test_audio_schedules():
    lin = linear_t(4)
    assert list(lin.shape) == [4]
    assert float(lin[0]) == 0.0
    cos = cosine_t(8)
    assert float(cos[0]) == 0.0
    assert float(cos[-1]) < 1.0

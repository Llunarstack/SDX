"""Genesis wave 306: impulse."""

from __future__ import annotations

from utils.audio.impulse import impulse


def test_impulse():
    x = impulse(n=16, index=3, amp=0.8)
    assert abs(float(x[3]) - 0.8) < 1e-6
    assert abs(float(x.sum()) - 0.8) < 1e-6

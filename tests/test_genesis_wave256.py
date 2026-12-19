"""Genesis wave 256: pan law."""

from __future__ import annotations

from utils.audio.pan_law import pan_gains


def test_pan_law():
    l, r = pan_gains(0.0)
    assert abs(l - r) < 1e-6
    l, r = pan_gains(-1.0)
    assert l > 0.99 and r < 0.01

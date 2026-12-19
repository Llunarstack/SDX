"""Genesis wave 461: soft_knee."""

from __future__ import annotations

from utils.audio.soft_knee import soft_knee_gain


def test_soft_knee():
    assert soft_knee_gain(-20.0, threshold_db=-12.0) == 0.0
    assert soft_knee_gain(0.0, threshold_db=-12.0, ratio=4.0, knee_db=0.0) < 0.0

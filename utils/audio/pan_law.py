"""Constant-power pan gain pair for stereo placement."""

from __future__ import annotations

import math


def pan_gains(pan: float) -> tuple[float, float]:
    """``pan`` in [-1,1] → (left_gain, right_gain) equal-power."""
    pan = max(-1.0, min(1.0, float(pan)))
    angle = (pan + 1.0) * 0.25 * math.pi
    return float(math.cos(angle)), float(math.sin(angle))

"""Genesis wave 437: peak_hold."""

from __future__ import annotations

import numpy as np
from utils.audio.peak_hold import peak_hold


def test_peak_hold():
    x = np.array([0.0, 1.0, 0.0, 0.0], dtype=np.float32)
    env = peak_hold(x, release_ms=50.0)
    assert env[1] >= 0.99
    assert env[-1] <= env[1]

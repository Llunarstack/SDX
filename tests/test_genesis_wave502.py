"""Genesis wave 502: time_stretch_naive."""

from __future__ import annotations

import numpy as np
from utils.audio.time_stretch_naive import time_stretch_naive


def test_time_stretch_naive():
    x = np.ones(1000, dtype=np.float32)
    y = time_stretch_naive(x, rate=2.0)
    assert y.size < x.size

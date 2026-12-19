"""Genesis wave 335: one-pole LPF."""

from __future__ import annotations

import numpy as np
from utils.audio.one_pole_lpf import one_pole_lpf


def test_one_pole_lpf():
    x = np.zeros(100, dtype=np.float32)
    x[10:] = 1.0
    y = one_pole_lpf(x, cutoff=0.2)
    assert float(y[10]) < 1.0 and float(y[-1]) > 0.9

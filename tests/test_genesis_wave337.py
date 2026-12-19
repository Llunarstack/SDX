"""Genesis wave 337: one-pole HPF."""

from __future__ import annotations

import numpy as np
from utils.audio.one_pole_hpf import one_pole_hpf


def test_one_pole_hpf():
    x = np.ones(200, dtype=np.float32) * 0.5
    y = one_pole_hpf(x, cutoff=0.05)
    assert abs(float(y[-1])) < 0.1

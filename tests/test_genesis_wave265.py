"""Genesis wave 265: noise gate."""

from __future__ import annotations

import numpy as np
from utils.audio.noise_gate import noise_gate


def test_noise_gate():
    x = np.array([0.001, 0.5, 0.001], dtype=np.float32)
    y = noise_gate(x, thresh=0.01)
    assert float(y[0]) == 0.0 and float(y[1]) == 0.5

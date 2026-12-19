"""Genesis wave 555: soft_gate."""

from __future__ import annotations

import numpy as np
from utils.audio.soft_gate import soft_gate


def test_soft_gate():
    x = np.array([0.01, 0.5], dtype=np.float32)
    y = soft_gate(x, threshold=0.05, ratio=4.0)
    assert abs(float(y[1]) - 0.5) < 1e-5
    assert abs(float(y[0])) < abs(float(x[0]))

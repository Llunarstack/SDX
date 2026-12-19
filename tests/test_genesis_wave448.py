"""Genesis wave 448: preemphasis."""

from __future__ import annotations

import numpy as np
from utils.audio.preemphasis import preemphasis


def test_preemphasis():
    x = np.ones(10, dtype=np.float32)
    y = preemphasis(x, coef=0.97)
    assert abs(y[0] - 1.0) < 1e-6
    assert abs(y[1] - 0.03) < 1e-5

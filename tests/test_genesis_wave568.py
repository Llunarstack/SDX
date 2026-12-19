"""Genesis wave 568: limiter_simple."""

from __future__ import annotations

import numpy as np
from utils.audio.limiter_simple import limiter_simple


def test_limiter_simple():
    x = np.array([0.5, 1.5, -1.2], dtype=np.float32)
    y = limiter_simple(x, threshold=0.9, makeup=1.0)
    assert abs(float(y[0]) - 0.5) < 1e-5
    assert abs(float(y[1])) <= 0.9 + 1e-5

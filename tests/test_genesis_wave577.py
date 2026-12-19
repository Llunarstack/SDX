"""Genesis wave 577: expand_simple."""

from __future__ import annotations

import numpy as np
from utils.audio.expand_simple import expand_simple


def test_expand_simple():
    x = np.array([0.05, 0.8], dtype=np.float32)
    y = expand_simple(x, threshold=0.2, ratio=2.0)
    assert float(y[0]) < float(x[0])
    assert abs(float(y[1]) - 0.8) < 1e-5

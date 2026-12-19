"""Genesis wave 572: compress_simple."""

from __future__ import annotations

import numpy as np
from utils.audio.compress_simple import compress_simple


def test_compress_simple():
    x = np.array([0.2, 1.0], dtype=np.float32)
    y = compress_simple(x, threshold=0.5, ratio=4.0)
    assert abs(float(y[0]) - 0.2) < 1e-5
    assert float(y[1]) < 1.0

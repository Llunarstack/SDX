"""Genesis wave 609: zero_cross_rate."""

from __future__ import annotations

import numpy as np
from utils.audio.zero_cross_rate import zero_cross_rate


def test_zero_cross_rate():
    x = np.array([1.0, -1.0, 1.0, -1.0], dtype=np.float32)
    assert zero_cross_rate(x) == 1.0

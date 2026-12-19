"""Genesis wave 315: ring mod."""

from __future__ import annotations

import numpy as np
from utils.audio.ring_mod import ring_mod


def test_ring_mod():
    c = np.ones(8, dtype=np.float32)
    m = np.array([1, -1, 1, -1, 1, -1, 1, -1], dtype=np.float32)
    y = ring_mod(c, m)
    assert float(y[0]) == 1.0 and float(y[1]) == -1.0

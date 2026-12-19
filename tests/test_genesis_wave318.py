"""Genesis wave 318: AM mod."""

from __future__ import annotations

import numpy as np
from utils.audio.am_mod import am_mod


def test_am_mod():
    c = np.ones(4, dtype=np.float32)
    m = np.array([0, 1, 0, -1], dtype=np.float32)
    y = am_mod(c, m, depth=0.5)
    assert abs(float(y[1]) - 1.5) < 1e-5

"""Genesis wave 357: expander."""

from __future__ import annotations

import numpy as np
from utils.audio.expander import expander


def test_expander():
    x = np.array([0.5, 0.05], dtype=np.float32)
    y = expander(x, threshold=0.1, ratio=2.0)
    assert abs(float(y[0]) - 0.5) < 1e-5
    assert abs(float(y[1])) < abs(float(x[1]))

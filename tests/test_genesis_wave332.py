"""Genesis wave 332: echo."""

from __future__ import annotations

import numpy as np
from utils.audio.echo import echo


def test_echo():
    x = np.zeros(5000, dtype=np.float32)
    x[0] = 1.0
    y = echo(x, delay=100, feedback=0.5, mix=1.0)
    assert abs(float(y[100]) - 0.5) < 1e-3

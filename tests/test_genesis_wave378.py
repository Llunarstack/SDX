"""Genesis wave 378: gain."""

from __future__ import annotations

import numpy as np
from utils.audio.gain import gain


def test_gain():
    x = np.ones(4, dtype=np.float32)
    assert abs(float(gain(x, amount=0.5)[0]) - 0.5) < 1e-5

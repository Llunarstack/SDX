"""Genesis wave 360: gate alias."""

from __future__ import annotations

import numpy as np
from utils.audio.gate import gate


def test_gate():
    x = np.array([0.001, 0.5], dtype=np.float32)
    y = gate(x, thresh=0.01)
    assert float(y[0]) == 0.0 and float(y[1]) == 0.5

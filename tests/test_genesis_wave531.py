"""Genesis wave 531: hard_gate."""

from __future__ import annotations

import numpy as np
from utils.audio.hard_gate import hard_gate


def test_hard_gate():
    x = np.array([0.01, 0.5, -0.01], dtype=np.float32)
    y = hard_gate(x, threshold=0.02)
    assert y.tolist() == [0.0, 0.5, 0.0]

"""Genesis wave 618: frame_energy."""

from __future__ import annotations

import numpy as np
from utils.audio.frame_energy import frame_energy


def test_frame_energy():
    x = np.ones(512, dtype=np.float32)
    y = frame_energy(x, window=256, hop=256)
    assert y.size == 2
    assert abs(float(y[0]) - 256.0) < 1e-3

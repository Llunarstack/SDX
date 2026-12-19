"""Genesis wave 309: silence pad."""

from __future__ import annotations

import numpy as np
from utils.audio.silence_pad import silence_pad


def test_silence_pad():
    x = np.ones(5, dtype=np.float32)
    y = silence_pad(x, lead=2, trail=3)
    assert len(y) == 10
    assert float(y[0]) == 0.0 and float(y[2]) == 1.0

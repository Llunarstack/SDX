"""Genesis wave 444: fade_exp."""

from __future__ import annotations

import numpy as np
from utils.audio.fade_exp import fade_exp


def test_fade_exp():
    x = np.ones(20, dtype=np.float32)
    y = fade_exp(x, fade_in=5, fade_out=5)
    assert y[0] == 0.0
    assert y[-1] == 0.0
    assert y[10] == 1.0

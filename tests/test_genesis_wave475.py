"""Genesis wave 475: window_rms."""

from __future__ import annotations

import numpy as np
from utils.audio.window_rms import window_rms


def test_window_rms():
    x = np.ones(1024, dtype=np.float32)
    y = window_rms(x, window=256, hop=256)
    assert y.size == 4
    assert abs(float(y[0]) - 1.0) < 1e-5

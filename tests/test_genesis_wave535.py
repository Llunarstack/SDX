"""Genesis wave 535: hann_window_apply."""

from __future__ import annotations

import numpy as np
from utils.audio.hann_window_apply import hann_window_apply


def test_hann_window_apply():
    x = np.ones(16, dtype=np.float32)
    y = hann_window_apply(x)
    assert abs(float(y[0])) < 1e-5
    assert float(y[8]) > 0.9

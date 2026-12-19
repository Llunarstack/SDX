"""Genesis wave 174: peak/rms normalize."""

from __future__ import annotations

import numpy as np
from utils.audio.peak_normalize import peak_normalize, rms_normalize


def test_normalize():
    x = np.array([0.0, 0.5, -0.25], dtype=np.float32)
    p = peak_normalize(x, peak=1.0)
    assert abs(float(np.max(np.abs(p))) - 1.0) < 1e-5
    r = rms_normalize(np.ones(100, dtype=np.float32) * 0.5, target_rms=0.1)
    assert abs(float(np.sqrt(np.mean(r * r))) - 0.1) < 1e-4

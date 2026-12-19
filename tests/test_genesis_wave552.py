"""Genesis wave 552: peak_normalize_stereo."""

from __future__ import annotations

import numpy as np
from utils.audio.peak_normalize_stereo import peak_normalize_stereo


def test_peak_normalize_stereo():
    x = np.array([[0.5, -0.25], [0.1, 0.0]], dtype=np.float32)
    y = peak_normalize_stereo(x, peak=1.0)
    assert abs(float(np.max(np.abs(y))) - 1.0) < 1e-5

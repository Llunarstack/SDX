"""Genesis wave 626: normalize_peak_stereo."""

from __future__ import annotations

import numpy as np
from utils.audio.normalize_peak_stereo import normalize_peak_stereo


def test_normalize_peak_stereo():
    x = np.array([[0.5, 0.0], [0.25, 0.0]], dtype=np.float32)
    y = normalize_peak_stereo(x)
    assert abs(float(np.max(np.abs(y))) - 1.0) < 1e-5

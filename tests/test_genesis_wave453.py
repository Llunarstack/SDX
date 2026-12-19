"""Genesis wave 453: stereo_to_mono."""

from __future__ import annotations

import numpy as np
from utils.audio.stereo_to_mono import stereo_to_mono


def test_stereo_to_mono():
    x = np.array([[1.0, 3.0], [5.0, 7.0]], dtype=np.float32)  # (2, N) channels-first
    y = stereo_to_mono(x)
    assert abs(float(y[0]) - 3.0) < 1e-6
    assert abs(float(y[1]) - 5.0) < 1e-6

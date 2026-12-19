"""Genesis wave 652: gain_stereo."""

from __future__ import annotations

import numpy as np
from utils.audio.gain_stereo import gain_stereo


def test_gain_stereo():
    x = np.ones((2, 3), dtype=np.float32) * 0.5
    y = gain_stereo(x, gain=2.0)
    assert abs(float(y[0, 0]) - 1.0) < 1e-5

"""Genesis wave 697: peak_stereo."""

from __future__ import annotations

import numpy as np
from utils.audio.peak_stereo import peak_stereo


def test_peak_stereo():
    x = np.array([[0.5, -0.8], [0.2, 0.1]], dtype=np.float32)
    lp, rp, g = peak_stereo(x)
    assert abs(lp - 0.8) < 1e-5
    assert abs(rp - 0.2) < 1e-5
    assert abs(g - 0.8) < 1e-5

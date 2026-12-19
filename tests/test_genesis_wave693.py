"""Genesis wave 693: rms_stereo."""

from __future__ import annotations

import numpy as np
from utils.audio.rms_stereo import rms_stereo


def test_rms_stereo():
    x = np.array([[1.0, 1.0], [0.0, 0.0]], dtype=np.float32)
    l, r, m = rms_stereo(x)
    assert abs(l - 1.0) < 1e-5
    assert abs(r) < 1e-5
    assert abs(m - 0.5) < 1e-5

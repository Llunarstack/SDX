"""Genesis wave 509: pan_stereo."""

from __future__ import annotations

import numpy as np
from utils.audio.pan_stereo import pan_stereo


def test_pan_stereo():
    x = np.ones(10, dtype=np.float32)
    y = pan_stereo(x, pan=0.0)
    assert y.shape == (2, 10)
    assert abs(float(y[0, 0]) - float(y[1, 0])) < 1e-5

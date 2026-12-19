"""Genesis wave 247: soft clip."""

from __future__ import annotations

import numpy as np
from utils.audio.soft_clip import soft_clip


def test_soft_clip():
    x = np.array([0.0, 2.0, -2.0], dtype=np.float32)
    y = soft_clip(x, drive=1.0)
    assert abs(float(y[0])) < 1e-6
    assert abs(float(y[1])) < 1.0

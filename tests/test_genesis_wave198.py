"""Genesis wave 198: RMS curve."""

from __future__ import annotations

import numpy as np
from utils.audio.frame_rms_curve import rms_curve, smooth_curve


def test_rms_curve():
    x = np.zeros(2048, dtype=np.float32)
    x[1000:1200] = 1.0
    c = rms_curve(x, frame=256, hop=128)
    assert c.max() > c.min()
    s = smooth_curve(c, win=3)
    assert s.shape == c.shape

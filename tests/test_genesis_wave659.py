"""Genesis wave 659: soft_clip_stereo."""

from __future__ import annotations

import numpy as np
from utils.audio.soft_clip_stereo import soft_clip_stereo


def test_soft_clip_stereo():
    x = np.array([[2.0, -2.0], [0.5, 0.0]], dtype=np.float32)
    y = soft_clip_stereo(x, drive=1.0)
    assert abs(float(y[0, 0])) < 1.0

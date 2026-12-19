"""Genesis wave 630: mix_stereo."""

from __future__ import annotations

import numpy as np
from utils.audio.mix_stereo import mix_stereo


def test_mix_stereo():
    a = np.ones((2, 4), dtype=np.float32)
    b = np.ones((2, 4), dtype=np.float32) * 0.5
    y = mix_stereo(a, b, gain_a=1.0, gain_b=1.0)
    assert abs(float(y[0, 0]) - 1.5) < 1e-5

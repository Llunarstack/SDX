"""Genesis wave 441: rms_normalize."""

from __future__ import annotations

import numpy as np
from utils.audio.rms import rms
from utils.audio.rms_normalize import rms_normalize


def test_rms_normalize():
    x = np.ones(100, dtype=np.float32) * 0.5
    y = rms_normalize(x, target=0.1)
    assert abs(rms(y) - 0.1) < 1e-5

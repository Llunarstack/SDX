"""Genesis wave 589: noise_floor."""

from __future__ import annotations

import numpy as np
from utils.audio.noise_floor import noise_floor


def test_noise_floor():
    x = np.array([0.01, 0.02, 0.5, 0.03], dtype=np.float32)
    assert noise_floor(x, percentile=25) < 0.1

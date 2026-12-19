"""Genesis wave 512: mix_bus."""

from __future__ import annotations

import numpy as np
from utils.audio.mix_bus import mix_bus


def test_mix_bus():
    a = np.ones(4, dtype=np.float32)
    b = np.ones(4, dtype=np.float32) * 2
    y = mix_bus([a, b], gains=[1.0, 0.5])
    assert abs(float(y[0]) - 2.0) < 1e-6

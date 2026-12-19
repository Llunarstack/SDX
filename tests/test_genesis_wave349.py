"""Genesis wave 349: distortion."""

from __future__ import annotations

import numpy as np
from utils.audio.distortion import distortion


def test_distortion():
    x = np.array([0.0, 0.8, -0.8], dtype=np.float32)
    y = distortion(x, drive=5.0, mix=1.0)
    assert float(np.max(np.abs(y))) <= 1.0 + 1e-5
    assert not np.allclose(x, y)

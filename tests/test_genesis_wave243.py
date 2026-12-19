"""Genesis wave 243: hard clip."""

from __future__ import annotations

import numpy as np
from utils.audio.hard_clip import hard_clip


def test_hard_clip():
    x = np.array([-2.0, 0.5, 3.0], dtype=np.float32)
    y = hard_clip(x, peak=1.0)
    assert float(y[0]) == -1.0 and float(y[2]) == 1.0

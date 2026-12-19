"""Genesis wave 799: min_signal / max_signal."""

from __future__ import annotations

import numpy as np
from utils.audio.max_signal import max_signal
from utils.audio.min_signal import min_signal


def test_wave799():
    x = np.array([-2.0, 5.0, 1.0], dtype=np.float32)
    assert min_signal(x) == -2.0
    assert max_signal(x) == 5.0

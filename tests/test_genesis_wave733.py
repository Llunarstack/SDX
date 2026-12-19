"""Genesis wave 733: max_abs / min_abs."""

from __future__ import annotations

import numpy as np
from utils.audio.max_abs import max_abs
from utils.audio.min_abs import min_abs


def test_max_min_abs():
    x = np.array([-2.0, 0.5, 1.0], dtype=np.float32)
    assert abs(max_abs(x) - 2.0) < 1e-6
    assert abs(min_abs(x) - 0.5) < 1e-6

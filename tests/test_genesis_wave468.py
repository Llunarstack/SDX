"""Genesis wave 468: find_peaks."""

from __future__ import annotations

import numpy as np
from utils.audio.find_peaks import find_peaks


def test_find_peaks():
    x = np.array([0, 1, 0, 2, 0, 3, 0], dtype=np.float32)
    assert find_peaks(x, min_height=0.5) == [1, 3, 5]

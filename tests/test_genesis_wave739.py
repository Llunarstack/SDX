"""Genesis wave 739: mean_abs."""

from __future__ import annotations

import numpy as np
from utils.audio.mean_abs import mean_abs


def test_mean_abs():
    assert abs(mean_abs(np.array([1.0, -1.0, 1.0, -1.0])) - 1.0) < 1e-6

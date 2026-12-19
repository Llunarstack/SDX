"""Genesis wave 399: audio length."""

from __future__ import annotations

import numpy as np
from utils.audio.length import duration_sec, n_samples


def test_length():
    x = np.zeros(22050, dtype=np.float32)
    assert n_samples(x) == 22050
    assert abs(duration_sec(x, sr=22050) - 1.0) < 1e-9

"""Genesis wave 272: normalize peak dB."""

from __future__ import annotations

import numpy as np
from utils.audio.normalize_peak_db import normalize_peak_db


def test_normalize_peak_db():
    x = np.array([0.0, 0.25, -0.1], dtype=np.float32)
    y = normalize_peak_db(x, target_db=-6.0)
    assert abs(float(np.max(np.abs(y))) - 10 ** (-6.0 / 20.0)) < 1e-5

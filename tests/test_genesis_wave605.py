"""Genesis wave 605: rms_db_array."""

from __future__ import annotations

import numpy as np
from utils.audio.rms_db_array import rms_db_array


def test_rms_db_array():
    y = rms_db_array(np.array([1.0, 0.1], dtype=np.float32))
    assert abs(float(y[0]) - 0.0) < 1e-5
    assert float(y[1]) < 0.0

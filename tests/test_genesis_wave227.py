"""Genesis wave 227: dB gain."""

from __future__ import annotations

import numpy as np
from utils.audio.db_gain import apply_db_gain, db_to_lin


def test_db_gain():
    assert abs(db_to_lin(0.0) - 1.0) < 1e-9
    x = np.ones(4, dtype=np.float32)
    y = apply_db_gain(x, -6.0)
    assert 0.4 < float(y[0]) < 0.6

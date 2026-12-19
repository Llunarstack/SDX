"""Genesis wave 580: stereo_balance_db."""

from __future__ import annotations

import numpy as np
from utils.audio.stereo_balance_db import stereo_balance_db


def test_stereo_balance_db():
    x = np.ones((2, 4), dtype=np.float32)
    y = stereo_balance_db(x, left_db=-6.0, right_db=0.0)
    assert float(y[0, 0]) < float(y[1, 0])

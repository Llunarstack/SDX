"""Genesis wave 312: mix_db."""

from __future__ import annotations

import numpy as np
from utils.audio.mix_db import mix_db


def test_mix_db():
    a = np.ones(10, dtype=np.float32) * 0.5
    b = np.ones(10, dtype=np.float32) * 0.5
    y = mix_db(a, b, gain_a_db=0.0, gain_b_db=0.0)
    assert abs(float(y[0]) - 1.0) < 1e-5

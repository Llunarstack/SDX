"""Genesis wave 321: FM mod."""

from __future__ import annotations

import numpy as np
from utils.audio.fm_mod import fm_mod


def test_fm_mod():
    m = np.zeros(1000, dtype=np.float32)
    y = fm_mod(m, sr=8000, carrier_hz=440.0, depth_hz=0.0, amp=0.5)
    assert len(y) == 1000
    assert abs(float(np.max(np.abs(y))) - 0.5) < 1e-3

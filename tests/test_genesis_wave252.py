"""Genesis wave 252: RMS dBFS."""

from __future__ import annotations

import numpy as np
from utils.audio.rms_db import rms_dbfs


def test_rms_dbfs():
    x = np.ones(100, dtype=np.float32)
    assert abs(rms_dbfs(x) - 0.0) < 1e-3
    assert rms_dbfs(x * 0.5) < -5

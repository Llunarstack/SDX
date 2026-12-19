"""Genesis wave 363: normalize RMS dB."""

from __future__ import annotations

import numpy as np
from utils.audio.normalize_rms_db import normalize_rms_db
from utils.audio.rms_db import rms_dbfs


def test_normalize_rms_db():
    x = np.ones(1000, dtype=np.float32) * 0.1
    y = normalize_rms_db(x, target_db=-20.0)
    assert abs(rms_dbfs(y) + 20.0) < 0.5

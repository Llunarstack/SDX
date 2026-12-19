"""Genesis wave 520: normalize_lufs_proxy."""

from __future__ import annotations

import math

import numpy as np
from utils.audio.normalize_lufs_proxy import normalize_lufs_proxy
from utils.audio.rms import rms


def test_normalize_lufs_proxy():
    x = np.ones(100, dtype=np.float32) * 0.25
    y = normalize_lufs_proxy(x, target_db=-20.0)
    level = rms(y)
    assert abs(20 * math.log10(level) + 20.0) < 0.5

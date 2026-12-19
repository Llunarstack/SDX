"""Apply left/right balance in dB to (2, N) stereo."""

from __future__ import annotations

import math

import numpy as np


def stereo_balance_db(x: np.ndarray, *, left_db: float = 0.0, right_db: float = 0.0) -> np.ndarray:
    a = np.asarray(x, dtype=np.float32)
    if a.ndim != 2 or a.shape[0] != 2:
        raise ValueError("expected (2, N) stereo")
    lg = math.pow(10.0, float(left_db) / 20.0)
    rg = math.pow(10.0, float(right_db) / 20.0)
    return np.stack([a[0] * lg, a[1] * rg], axis=0).astype(np.float32)

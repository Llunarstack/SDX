"""Adjust stereo width via mid/side gains in dB."""

from __future__ import annotations

import math

import numpy as np


def stereo_width_db(x: np.ndarray, *, side_db: float = 0.0) -> np.ndarray:
    a = np.asarray(x, dtype=np.float32)
    if a.ndim != 2 or a.shape[0] != 2:
        raise ValueError("expected (2, N) stereo")
    mid = 0.5 * (a[0] + a[1])
    side = 0.5 * (a[0] - a[1])
    g = math.pow(10.0, float(side_db) / 20.0)
    side = side * g
    left = mid + side
    right = mid - side
    return np.stack([left, right], axis=0).astype(np.float32)

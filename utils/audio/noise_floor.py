"""Estimate noise floor as a low percentile of absolute amplitude."""

from __future__ import annotations

import numpy as np


def noise_floor(x: np.ndarray, *, percentile: float = 10.0) -> float:
    a = np.abs(np.asarray(x, dtype=np.float32).reshape(-1))
    if a.size == 0:
        return 0.0
    return float(np.percentile(a, float(percentile)))

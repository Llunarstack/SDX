"""Peak-normalize mono signal to target amplitude."""

from __future__ import annotations

import numpy as np


def normalize_peak(x: np.ndarray, peak: float = 1.0, eps: float = 1e-12) -> np.ndarray:
    a = np.asarray(x, dtype=np.float32).reshape(-1)
    if a.size == 0:
        return a.copy()
    cur = float(np.max(np.abs(a)))
    if cur <= float(eps):
        return a.copy()
    return (a * (float(peak) / cur)).astype(np.float32)

"""Trim leading/trailing samples below threshold."""

from __future__ import annotations

import numpy as np


def trim_silence(x: np.ndarray, threshold: float = 1e-3) -> np.ndarray:
    a = np.asarray(x, dtype=np.float32).reshape(-1)
    if a.size == 0:
        return a.copy()
    thr = abs(float(threshold))
    mask = np.abs(a) >= thr
    if not np.any(mask):
        return np.zeros(0, dtype=np.float32)
    idx = np.where(mask)[0]
    return a[idx[0] : idx[-1] + 1].copy()

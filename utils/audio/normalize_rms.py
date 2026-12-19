"""RMS-normalize mono signal to target RMS."""

from __future__ import annotations

import numpy as np


def normalize_rms(x: np.ndarray, target: float = 0.1, eps: float = 1e-12) -> np.ndarray:
    a = np.asarray(x, dtype=np.float32).reshape(-1)
    if a.size == 0:
        return a.copy()
    rms = float(np.sqrt(np.mean(a * a)))
    if rms <= float(eps):
        return a.copy()
    return (a * (float(target) / rms)).astype(np.float32)

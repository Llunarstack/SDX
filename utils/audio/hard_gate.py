"""Hard noise gate: zero samples below threshold."""

from __future__ import annotations

import numpy as np


def hard_gate(x: np.ndarray, threshold: float = 0.01) -> np.ndarray:
    a = np.asarray(x, dtype=np.float32).reshape(-1)
    thr = abs(float(threshold))
    out = a.copy()
    out[np.abs(out) < thr] = 0.0
    return out

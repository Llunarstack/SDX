"""Simple hard noise gate with hold samples."""

from __future__ import annotations

import numpy as np


def noise_gate_simple(
    x: np.ndarray,
    threshold: float = 0.02,
    hold: int = 0,
) -> np.ndarray:
    a = np.asarray(x, dtype=np.float32).reshape(-1)
    thr = abs(float(threshold))
    h = max(0, int(hold))
    out = a.copy()
    open_left = 0
    for i, sample in enumerate(a):
        if abs(float(sample)) >= thr:
            open_left = h
            continue
        if open_left > 0:
            open_left -= 1
            continue
        out[i] = 0.0
    return out

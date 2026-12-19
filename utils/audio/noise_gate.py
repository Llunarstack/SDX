"""Simple noise gate: zero samples below a threshold (with optional hold)."""

from __future__ import annotations

import numpy as np


def noise_gate(x: np.ndarray, *, thresh: float = 0.02, hold: int = 0) -> np.ndarray:
    a = np.asarray(x, dtype=np.float32).copy().reshape(-1)
    open_ = False
    held = 0
    for i, sample in enumerate(a):
        if abs(sample) >= thresh:
            open_ = True
            held = hold
        elif held > 0:
            held -= 1
        else:
            open_ = False
        if not open_:
            a[i] = 0.0
    return a

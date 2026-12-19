"""One-pole low-pass filter."""

from __future__ import annotations

import numpy as np


def one_pole_lpf(x: np.ndarray, *, cutoff: float = 0.1) -> np.ndarray:
    """``cutoff`` in (0,1] ≈ normalized smoothing coefficient."""
    a = np.asarray(x, dtype=np.float32).reshape(-1)
    c = float(min(1.0, max(1e-6, cutoff)))
    out = np.empty_like(a)
    prev = 0.0
    for i, sample in enumerate(a):
        prev = prev + c * (float(sample) - prev)
        out[i] = prev
    return out

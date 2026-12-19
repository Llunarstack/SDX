"""Simple one-pole high-shelf EQ (gain above cutoff)."""

from __future__ import annotations

import math

import numpy as np


def highshelf(
    x: np.ndarray,
    *,
    sr: float = 48000.0,
    cutoff_hz: float = 8000.0,
    gain_db: float = 6.0,
) -> np.ndarray:
    a = np.asarray(x, dtype=np.float32).reshape(-1)
    if a.size == 0:
        return a.copy()
    g = 10.0 ** (float(gain_db) / 20.0)
    w = 2.0 * math.pi * float(cutoff_hz) / float(sr)
    alpha = math.exp(-w)
    # Lowpass then shelf: y = x + (g-1)*lp
    y = np.empty_like(a)
    lp = 0.0
    for i, sample in enumerate(a):
        lp = alpha * lp + (1.0 - alpha) * float(sample)
        y[i] = float(sample) + (g - 1.0) * lp
    return y.astype(np.float32)

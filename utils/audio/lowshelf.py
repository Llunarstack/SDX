"""Simple one-pole low-shelf EQ (gain below cutoff)."""

from __future__ import annotations

import math

import numpy as np


def lowshelf(
    x: np.ndarray,
    *,
    sr: float = 48000.0,
    cutoff_hz: float = 200.0,
    gain_db: float = 6.0,
) -> np.ndarray:
    a = np.asarray(x, dtype=np.float32).reshape(-1)
    if a.size == 0:
        return a.copy()
    g = 10.0 ** (float(gain_db) / 20.0)
    w = 2.0 * math.pi * float(cutoff_hz) / float(sr)
    alpha = math.exp(-w)
    y = np.empty_like(a)
    lp = 0.0
    for i, sample in enumerate(a):
        lp = alpha * lp + (1.0 - alpha) * float(sample)
        # Boost/cut the lowpass portion relative to dry
        y[i] = float(sample) + (g - 1.0) * lp
    return y.astype(np.float32)

"""Peak-hold envelope (attack instant, release exponential)."""

from __future__ import annotations

import math

import numpy as np


def peak_hold(
    x: np.ndarray,
    *,
    sr: float = 48000.0,
    release_ms: float = 200.0,
) -> np.ndarray:
    a = np.asarray(x, dtype=np.float32).reshape(-1)
    if a.size == 0:
        return a.copy()
    release = math.exp(-1.0 / max(1.0, float(sr) * float(release_ms) / 1000.0))
    env = np.empty_like(a)
    level = 0.0
    for i, sample in enumerate(a):
        mag = abs(float(sample))
        if mag > level:
            level = mag
        else:
            level = release * level + (1.0 - release) * mag
        env[i] = level
    return env

"""Simple feedforward delay with mix."""

from __future__ import annotations

import numpy as np


def delay_simple(
    x: np.ndarray,
    delay_samples: int,
    mix: float = 0.5,
    feedback: float = 0.0,
) -> np.ndarray:
    a = np.asarray(x, dtype=np.float32).reshape(-1)
    d = max(0, int(delay_samples))
    if a.size == 0 or d == 0:
        return a.copy()
    m = float(np.clip(mix, 0.0, 1.0))
    fb = float(np.clip(feedback, 0.0, 0.95))
    out = a.copy()
    buf = np.zeros(d, dtype=np.float32)
    bi = 0
    for i in range(a.size):
        delayed = buf[bi]
        y = (1.0 - m) * a[i] + m * delayed
        buf[bi] = a[i] + fb * delayed
        bi = (bi + 1) % d
        out[i] = y
    return out

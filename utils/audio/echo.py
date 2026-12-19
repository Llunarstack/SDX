"""Feedback echo / delay line."""

from __future__ import annotations

import numpy as np


def echo(
    x: np.ndarray,
    *,
    delay: int = 2000,
    feedback: float = 0.4,
    mix: float = 0.35,
) -> np.ndarray:
    a = np.asarray(x, dtype=np.float32).reshape(-1)
    if delay < 1:
        raise ValueError("delay must be >= 1")
    out = a.copy()
    fb = float(feedback)
    mx = float(min(1.0, max(0.0, mix)))
    for i in range(delay, len(a)):
        out[i] = a[i] + fb * out[i - delay]
    return ((1.0 - mx) * a + mx * out).astype(np.float32)

"""Simple vibrato via fractional delay (linear interp)."""

from __future__ import annotations

import numpy as np


def vibrato(
    x: np.ndarray,
    rate: float = 5.0,
    depth: float = 0.002,
    sr: float = 44100.0,
) -> np.ndarray:
    a = np.asarray(x, dtype=np.float32).reshape(-1)
    n = a.size
    if n == 0:
        return a.copy()
    t = np.arange(n, dtype=np.float32) / float(sr)
    delay = float(depth) * float(sr) * (0.5 * (1.0 + np.sin(2.0 * np.pi * float(rate) * t)))
    out = np.empty(n, dtype=np.float32)
    for i in range(n):
        src = float(i) - float(delay[i])
        if src <= 0.0:
            out[i] = a[0]
            continue
        if src >= n - 1:
            out[i] = a[-1]
            continue
        lo = int(src)
        hi = lo + 1
        frac = src - lo
        out[i] = (1.0 - frac) * a[lo] + frac * a[hi]
    return out

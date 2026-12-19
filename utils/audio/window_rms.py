"""Frame-wise RMS over a sliding window."""

from __future__ import annotations

import numpy as np


def window_rms(x: np.ndarray, *, window: int = 512, hop: int = 256) -> np.ndarray:
    a = np.asarray(x, dtype=np.float32).reshape(-1)
    w = max(1, int(window))
    h = max(1, int(hop))
    if a.size < w:
        return np.array([float(np.sqrt(np.mean(a * a)))] if a.size else np.zeros(0, dtype=np.float32), dtype=np.float32)
    vals = []
    for start in range(0, a.size - w + 1, h):
        chunk = a[start : start + w]
        vals.append(float(np.sqrt(np.mean(chunk * chunk))))
    return np.asarray(vals, dtype=np.float32)

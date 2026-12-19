"""Frame-wise absolute peak of mono signal."""

from __future__ import annotations

import numpy as np


def peak_frames(x: np.ndarray, frame: int) -> np.ndarray:
    a = np.asarray(x, dtype=np.float32).reshape(-1)
    f = max(1, int(frame))
    if a.size == 0:
        return np.zeros(0, dtype=np.float32)
    n = a.size // f
    if n == 0:
        return np.array([float(np.max(np.abs(a)))], dtype=np.float32)
    shaped = a[: n * f].reshape(n, f)
    return np.max(np.abs(shaped), axis=1).astype(np.float32)

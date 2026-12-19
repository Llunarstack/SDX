"""Linear fade-in/out on mono edges."""

from __future__ import annotations

import numpy as np


def fade_edges(x: np.ndarray, fade: int) -> np.ndarray:
    a = np.asarray(x, dtype=np.float32).reshape(-1).copy()
    n = int(a.size)
    f = max(0, min(int(fade), n // 2))
    if f == 0 or n == 0:
        return a
    ramp = np.linspace(0.0, 1.0, f, dtype=np.float32)
    a[:f] *= ramp
    a[-f:] *= ramp[::-1]
    return a

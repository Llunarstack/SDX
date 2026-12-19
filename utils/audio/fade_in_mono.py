"""Linear fade-in over first n samples."""

from __future__ import annotations

import numpy as np


def fade_in_mono(x: np.ndarray, fade: int) -> np.ndarray:
    a = np.asarray(x, dtype=np.float32).reshape(-1).copy()
    f = max(0, min(int(fade), a.size))
    if f == 0:
        return a
    a[:f] *= np.linspace(0.0, 1.0, f, dtype=np.float32)
    return a

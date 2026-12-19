"""Simple wavefolder: fold samples outside [-1,1]."""

from __future__ import annotations

import numpy as np


def waveshape_fold(x: np.ndarray) -> np.ndarray:
    a = np.asarray(x, dtype=np.float32).reshape(-1).copy()
    for i, sample in enumerate(a):
        v = float(sample)
        while v > 1.0 or v < -1.0:
            if v > 1.0:
                v = 2.0 - v
            else:
                v = -2.0 - v
        a[i] = v
    return a

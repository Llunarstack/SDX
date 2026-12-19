"""Count zero-crossings for noisy vs tonal classification scaffolds."""

from __future__ import annotations

import numpy as np


def zero_crossing_rate(x: np.ndarray) -> float:
    a = np.asarray(x, dtype=np.float32).reshape(-1)
    if a.size < 2:
        return 0.0
    signs = np.sign(a)
    signs[signs == 0] = 1
    return float(np.mean(signs[1:] != signs[:-1]))

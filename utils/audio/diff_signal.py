"""First difference of mono signal."""

from __future__ import annotations

import numpy as np


def diff_signal(x: np.ndarray) -> np.ndarray:
    a = np.asarray(x, dtype=np.float32).reshape(-1)
    if a.size < 2:
        return np.zeros(0, dtype=np.float32)
    return np.diff(a).astype(np.float32)

"""Index of min sample."""

from __future__ import annotations

import numpy as np


def argmin_signal(x: np.ndarray) -> int:
    a = np.asarray(x, dtype=np.float32).reshape(-1)
    if a.size == 0:
        return -1
    return int(np.argmin(a))

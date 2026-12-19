"""Index of max sample."""

from __future__ import annotations

import numpy as np


def argmax_signal(x: np.ndarray) -> int:
    a = np.asarray(x, dtype=np.float32).reshape(-1)
    if a.size == 0:
        return -1
    return int(np.argmax(a))

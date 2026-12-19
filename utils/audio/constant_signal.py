"""Create constant mono signal of length n."""

from __future__ import annotations

import numpy as np


def constant_signal(n: int, value: float = 0.0) -> np.ndarray:
    length = max(0, int(n))
    return np.full(length, float(value), dtype=np.float32)

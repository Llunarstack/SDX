"""Generate a click train (impulse sequence) for onset tests."""

from __future__ import annotations

import numpy as np


def click_train(
    *,
    n: int,
    period: int = 100,
    amp: float = 1.0,
    width: int = 1,
) -> np.ndarray:
    if n < 0 or period < 1 or width < 1:
        raise ValueError("invalid n/period/width")
    out = np.zeros(n, dtype=np.float32)
    for i in range(0, n, period):
        out[i : min(n, i + width)] = amp
    return out

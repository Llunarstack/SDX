"""Unit impulse / Dirac delta sample buffer."""

from __future__ import annotations

import numpy as np


def impulse(*, n: int, index: int = 0, amp: float = 1.0) -> np.ndarray:
    if n < 1:
        raise ValueError("n must be >= 1")
    if not 0 <= index < n:
        raise ValueError("index out of range")
    out = np.zeros(n, dtype=np.float32)
    out[index] = amp
    return out

"""Unit impulse (Dirac) of length n at index."""

from __future__ import annotations

import numpy as np


def click_impulse(n: int, index: int = 0, amp: float = 1.0) -> np.ndarray:
    length = max(0, int(n))
    out = np.zeros(length, dtype=np.float32)
    if length == 0:
        return out
    i = int(index) % length
    out[i] = float(amp)
    return out

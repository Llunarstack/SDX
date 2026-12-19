"""Balance of ``(2, n)`` stereo: -1 full left, +1 full right."""

from __future__ import annotations

import numpy as np


def stereo_balance(x: np.ndarray, balance: float) -> np.ndarray:
    a = np.asarray(x, dtype=np.float32)
    if a.ndim != 2 or a.shape[0] != 2:
        raise ValueError("expected (2, N) stereo")
    b = float(np.clip(balance, -1.0, 1.0))
    left_gain = 1.0 if b <= 0.0 else 1.0 - b
    right_gain = 1.0 if b >= 0.0 else 1.0 + b
    out = a.copy()
    out[0] *= left_gain
    out[1] *= right_gain
    return out

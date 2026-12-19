"""Mix two mono signals with gains."""

from __future__ import annotations

import numpy as np


def mix_mono(a: np.ndarray, b: np.ndarray, gain_a: float = 1.0, gain_b: float = 1.0) -> np.ndarray:
    x = np.asarray(a, dtype=np.float32).reshape(-1)
    y = np.asarray(b, dtype=np.float32).reshape(-1)
    n = min(x.size, y.size)
    return (x[:n] * float(gain_a) + y[:n] * float(gain_b)).astype(np.float32)

"""Ring modulate two mono signals (multiply)."""

from __future__ import annotations

import numpy as np


def ring_modulate(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    x = np.asarray(a, dtype=np.float32).reshape(-1)
    y = np.asarray(b, dtype=np.float32).reshape(-1)
    n = min(x.size, y.size)
    return (x[:n] * y[:n]).astype(np.float32)

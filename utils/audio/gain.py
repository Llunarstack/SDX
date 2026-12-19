"""Linear gain multiply."""

from __future__ import annotations

import numpy as np


def gain(x: np.ndarray, *, amount: float = 1.0) -> np.ndarray:
    return (np.asarray(x, dtype=np.float32) * float(amount)).astype(np.float32)

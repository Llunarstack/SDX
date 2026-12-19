"""Hard brickwall limiter."""

from __future__ import annotations

import numpy as np


def limiter_simple(x: np.ndarray, ceiling: float = 1.0) -> np.ndarray:
    a = np.asarray(x, dtype=np.float32).reshape(-1)
    c = abs(float(ceiling))
    return np.clip(a, -c, c).astype(np.float32)

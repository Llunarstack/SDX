"""Create mono buffer filled with a constant."""

from __future__ import annotations

import numpy as np


def fill_value(n: int, value: float = 0.0) -> np.ndarray:
    return np.full(max(0, int(n)), float(value), dtype=np.float32)

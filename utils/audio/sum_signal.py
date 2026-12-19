"""Sum of mono samples."""

from __future__ import annotations

import numpy as np


def sum_signal(x: np.ndarray) -> float:
    return float(np.sum(np.asarray(x, dtype=np.float32)))

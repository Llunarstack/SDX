"""Signal energy = sum(x^2)."""

from __future__ import annotations

import numpy as np


def energy(x: np.ndarray) -> float:
    a = np.asarray(x, dtype=np.float64).reshape(-1)
    return float(np.sum(a * a))

"""Replace NaN/Inf with zeros."""

from __future__ import annotations

import numpy as np


def sanitize(x: np.ndarray) -> np.ndarray:
    a = np.asarray(x, dtype=np.float32).copy()
    a[~np.isfinite(a)] = 0.0
    return a

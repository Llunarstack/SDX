"""Replace non-finite samples with a fill value."""

from __future__ import annotations

import numpy as np


def replace_nonfinite(x: np.ndarray, *, fill: float = 0.0) -> np.ndarray:
    a = np.asarray(x, dtype=np.float32).copy()
    a[~np.isfinite(a)] = float(fill)
    return a

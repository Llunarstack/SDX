"""Histogram of mono samples into n bins over [lo, hi]."""

from __future__ import annotations

import numpy as np


def histogram_signal(
    x: np.ndarray,
    *,
    bins: int = 16,
    lo: float = -1.0,
    hi: float = 1.0,
) -> np.ndarray:
    a = np.asarray(x, dtype=np.float32).reshape(-1)
    hist, _ = np.histogram(a, bins=max(1, int(bins)), range=(float(lo), float(hi)))
    return hist.astype(np.int64)

"""Z-score normalize mono signal."""

from __future__ import annotations

import numpy as np


def zscore_signal(x: np.ndarray, *, eps: float = 1e-12) -> np.ndarray:
    a = np.asarray(x, dtype=np.float32).reshape(-1)
    mu = float(np.mean(a)) if a.size else 0.0
    sd = float(np.std(a)) if a.size else 0.0
    return ((a - mu) / max(sd, eps)).astype(np.float32)

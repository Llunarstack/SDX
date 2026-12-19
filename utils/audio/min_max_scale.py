"""Min-max scale mono to [0,1]."""

from __future__ import annotations

import numpy as np


def min_max_scale(x: np.ndarray, *, eps: float = 1e-12) -> np.ndarray:
    a = np.asarray(x, dtype=np.float32).reshape(-1)
    lo = float(np.min(a)) if a.size else 0.0
    hi = float(np.max(a)) if a.size else 0.0
    return ((a - lo) / max(hi - lo, eps)).astype(np.float32)

"""Duration in seconds for mono or (2,N) audio."""

from __future__ import annotations

import numpy as np


def duration_seconds(x: np.ndarray, *, sr: float = 48000.0) -> float:
    a = np.asarray(x)
    n = a.shape[-1] if a.ndim >= 1 else 0
    if a.ndim == 2 and a.shape[0] == 2:
        n = a.shape[1]
    elif a.ndim == 1:
        n = a.shape[0]
    return float(n) / float(sr) if sr else 0.0

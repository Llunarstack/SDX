"""Peak-normalize (2, N) stereo preserving balance."""

from __future__ import annotations

import numpy as np


def peak_normalize_stereo(x: np.ndarray, *, peak: float = 1.0, eps: float = 1e-12) -> np.ndarray:
    a = np.asarray(x, dtype=np.float32)
    if a.ndim != 2 or a.shape[0] != 2:
        raise ValueError("expected (2, N) stereo")
    m = float(np.max(np.abs(a)))
    if m < eps:
        return a.copy()
    return (a * (float(peak) / m)).astype(np.float32)

"""Average stereo (2, N) or (N, 2) down to mono."""

from __future__ import annotations

import numpy as np


def stereo_to_mono(x: np.ndarray) -> np.ndarray:
    a = np.asarray(x, dtype=np.float32)
    if a.ndim == 1:
        return a.copy()
    if a.ndim != 2:
        raise ValueError("expected 1D mono or 2D stereo")
    if a.shape[0] == 2:
        return ((a[0] + a[1]) * 0.5).astype(np.float32)
    if a.shape[1] == 2:
        return ((a[:, 0] + a[:, 1]) * 0.5).astype(np.float32)
    raise ValueError("stereo axis must have size 2")

"""Trim (2,N) stereo to [start:stop] samples."""

from __future__ import annotations

import numpy as np


def trim_stereo(x: np.ndarray, start: int = 0, stop: int | None = None) -> np.ndarray:
    a = np.asarray(x, dtype=np.float32)
    if a.ndim != 2 or a.shape[0] != 2:
        raise ValueError("expected (2, N) stereo")
    s = max(0, int(start))
    e = a.shape[1] if stop is None else max(s, min(a.shape[1], int(stop)))
    return a[:, s:e].copy()

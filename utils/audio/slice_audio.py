"""Slice mono audio [start:stop]."""

from __future__ import annotations

import numpy as np


def slice_audio(x: np.ndarray, start: int = 0, stop: int | None = None) -> np.ndarray:
    a = np.asarray(x, dtype=np.float32).reshape(-1)
    s = max(0, int(start))
    e = a.size if stop is None else max(s, min(a.size, int(stop)))
    return a[s:e].copy()

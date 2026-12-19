"""Split mono into two halves (extra sample goes to second)."""

from __future__ import annotations

import numpy as np


def split_mono(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    a = np.asarray(x, dtype=np.float32).reshape(-1)
    mid = a.size // 2
    return a[:mid].copy(), a[mid:].copy()

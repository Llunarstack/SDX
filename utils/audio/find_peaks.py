"""Simple peak finder on a 1D envelope (local maxima)."""

from __future__ import annotations

import numpy as np


def find_peaks(x: np.ndarray, *, min_height: float = 0.0, min_distance: int = 1) -> list[int]:
    a = np.asarray(x, dtype=np.float32).reshape(-1)
    if a.size < 3:
        return []
    dist = max(1, int(min_distance))
    idxs: list[int] = []
    last = -dist
    for i in range(1, a.size - 1):
        if a[i] >= float(min_height) and a[i] > a[i - 1] and a[i] >= a[i + 1]:
            if i - last >= dist:
                idxs.append(i)
                last = i
    return idxs

"""Per-frame energy (sum of squares) with hop."""

from __future__ import annotations

import numpy as np


def frame_energy(x: np.ndarray, *, window: int = 512, hop: int = 256) -> np.ndarray:
    a = np.asarray(x, dtype=np.float32).reshape(-1)
    w = max(1, int(window))
    h = max(1, int(hop))
    if a.size < w:
        return np.array([float(np.sum(a * a))] if a.size else np.zeros(0), dtype=np.float32)
    vals = [float(np.sum(a[i : i + w] ** 2)) for i in range(0, a.size - w + 1, h)]
    return np.asarray(vals, dtype=np.float32)

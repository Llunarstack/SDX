"""Sum multiple mono buffers with optional per-track gains."""

from __future__ import annotations

import numpy as np


def mix_bus(tracks: list[np.ndarray], *, gains: list[float] | None = None) -> np.ndarray:
    if not tracks:
        return np.zeros(0, dtype=np.float32)
    arrays = [np.asarray(t, dtype=np.float32).reshape(-1) for t in tracks]
    n = max(a.size for a in arrays)
    out = np.zeros(n, dtype=np.float32)
    g = list(gains) if gains is not None else [1.0] * len(arrays)
    if len(g) != len(arrays):
        raise ValueError("gains length must match tracks")
    for a, gain in zip(arrays, g, strict=True):
        out[: a.size] += a * float(gain)
    return out

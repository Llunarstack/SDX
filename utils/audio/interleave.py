"""Interleave / deinterleave stereo sample buffers."""

from __future__ import annotations

import numpy as np


def interleave(left: np.ndarray, right: np.ndarray) -> np.ndarray:
    """Return ``(n, 2)`` from two mono arrays."""
    l = np.asarray(left, dtype=np.float32).reshape(-1)
    r = np.asarray(right, dtype=np.float32).reshape(-1)
    n = min(len(l), len(r))
    out = np.empty((n, 2), dtype=np.float32)
    out[:, 0] = l[:n]
    out[:, 1] = r[:n]
    return out


def deinterleave(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    a = np.asarray(x, dtype=np.float32)
    if a.ndim == 2 and a.shape[1] == 2:
        return a[:, 0].copy(), a[:, 1].copy()
    if a.ndim == 2 and a.shape[0] == 2:
        return a[0].copy(), a[1].copy()
    raise ValueError(f"expected interleaved stereo, got {a.shape}")

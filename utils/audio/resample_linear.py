"""Linear resample for mono waveforms (no scipy dependency)."""

from __future__ import annotations

import numpy as np


def resample_linear(x: np.ndarray, *, src_sr: int, dst_sr: int) -> np.ndarray:
    """Resample 1-D audio with linear interpolation."""
    x = np.asarray(x, dtype=np.float32).reshape(-1)
    if src_sr <= 0 or dst_sr <= 0:
        raise ValueError("sample rates must be positive")
    if src_sr == dst_sr or x.size == 0:
        return x.copy()
    duration = x.size / float(src_sr)
    n_out = max(1, int(round(duration * dst_sr)))
    t_src = np.linspace(0.0, 1.0, x.size, dtype=np.float64)
    t_dst = np.linspace(0.0, 1.0, n_out, dtype=np.float64)
    return np.interp(t_dst, t_src, x.astype(np.float64)).astype(np.float32)

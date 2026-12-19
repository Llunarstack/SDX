"""One-pole high-pass filter (complement of LPF)."""

from __future__ import annotations

import numpy as np

from utils.audio.one_pole_lpf import one_pole_lpf


def one_pole_hpf(x: np.ndarray, *, cutoff: float = 0.1) -> np.ndarray:
    a = np.asarray(x, dtype=np.float32).reshape(-1)
    return (a - one_pole_lpf(a, cutoff=cutoff)).astype(np.float32)

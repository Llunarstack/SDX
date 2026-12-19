"""Clip mono samples to [lo, hi]."""

from __future__ import annotations

import numpy as np


def clip_signal(x: np.ndarray, lo: float = -1.0, hi: float = 1.0) -> np.ndarray:
    return np.clip(np.asarray(x, dtype=np.float32), float(lo), float(hi)).astype(np.float32)

"""Cumulative product of mono signal."""

from __future__ import annotations

import numpy as np


def cumprod_signal(x: np.ndarray) -> np.ndarray:
    return np.cumprod(np.asarray(x, dtype=np.float32).reshape(-1)).astype(np.float32)

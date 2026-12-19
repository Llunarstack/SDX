"""Cumulative sum of mono signal."""

from __future__ import annotations

import numpy as np


def cumsum_signal(x: np.ndarray) -> np.ndarray:
    return np.cumsum(np.asarray(x, dtype=np.float32).reshape(-1)).astype(np.float32)

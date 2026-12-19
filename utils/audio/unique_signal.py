"""Unique sorted sample values."""

from __future__ import annotations

import numpy as np


def unique_signal(x: np.ndarray) -> np.ndarray:
    return np.unique(np.asarray(x, dtype=np.float32).reshape(-1))

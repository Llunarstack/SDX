"""Circular shift mono samples."""

from __future__ import annotations

import numpy as np


def roll_signal(x: np.ndarray, shift: int) -> np.ndarray:
    a = np.asarray(x, dtype=np.float32).reshape(-1)
    return np.roll(a, int(shift)).astype(np.float32)

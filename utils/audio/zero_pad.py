"""Pad waveform with leading/trailing zeros."""

from __future__ import annotations

import numpy as np


def zero_pad(x: np.ndarray, *, left: int = 0, right: int = 0) -> np.ndarray:
    a = np.asarray(x, dtype=np.float32).reshape(-1)
    return np.pad(a, (max(0, int(left)), max(0, int(right))), mode="constant")

"""Zeros with same shape/dtype as input."""

from __future__ import annotations

import numpy as np


def empty_like_audio(x: np.ndarray) -> np.ndarray:
    a = np.asarray(x, dtype=np.float32)
    return np.zeros_like(a)

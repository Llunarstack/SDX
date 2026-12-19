"""Sigmoid waveshaper centered at 0."""

from __future__ import annotations

import numpy as np


def waveshape_sigmoid(x: np.ndarray, k: float = 2.0) -> np.ndarray:
    a = np.asarray(x, dtype=np.float32).reshape(-1)
    kk = float(k)
    # 2/(1+e^{-kx})-1
    return (2.0 / (1.0 + np.exp(-kk * a)) - 1.0).astype(np.float32)

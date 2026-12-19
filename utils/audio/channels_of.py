"""Infer channel count: 1 for mono, 2 for (2,N)/(N,2)."""

from __future__ import annotations

import numpy as np


def channels_of(x: np.ndarray) -> int:
    a = np.asarray(x)
    if a.ndim == 1:
        return 1
    if a.ndim == 2 and a.shape[0] == 2:
        return 2
    if a.ndim == 2 and a.shape[1] == 2:
        return 2
    return 1

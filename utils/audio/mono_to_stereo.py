"""Duplicate mono into stereo L=R."""

from __future__ import annotations

import numpy as np


def mono_to_stereo(x: np.ndarray) -> np.ndarray:
    a = np.asarray(x, dtype=np.float32).reshape(-1)
    out = np.empty((a.size, 2), dtype=np.float32)
    out[:, 0] = a
    out[:, 1] = a
    return out

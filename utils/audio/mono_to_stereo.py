"""Duplicate mono into channel-first stereo ``(2, n)``, L = R."""

from __future__ import annotations

import numpy as np


def mono_to_stereo(x: np.ndarray) -> np.ndarray:
    a = np.asarray(x, dtype=np.float32).reshape(-1)
    return np.stack([a, a], axis=0)

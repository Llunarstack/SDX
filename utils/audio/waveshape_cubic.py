"""Cubic soft waveshaper: x - x^3/3."""

from __future__ import annotations

import numpy as np


def waveshape_cubic(x: np.ndarray) -> np.ndarray:
    a = np.asarray(x, dtype=np.float32).reshape(-1)
    clipped = np.clip(a, -1.0, 1.0)
    return (clipped - (clipped**3) / 3.0).astype(np.float32)

"""Invert polarity of mono samples."""

from __future__ import annotations

import numpy as np


def invert_polarity(x: np.ndarray) -> np.ndarray:
    a = np.asarray(x, dtype=np.float32).reshape(-1)
    return (-a).astype(np.float32)

"""Invert polarity of (2,N) stereo."""

from __future__ import annotations

import numpy as np


def invert_stereo(x: np.ndarray) -> np.ndarray:
    a = np.asarray(x, dtype=np.float32)
    if a.ndim != 2 or a.shape[0] != 2:
        raise ValueError("expected (2, N) stereo")
    return (-a).astype(np.float32)

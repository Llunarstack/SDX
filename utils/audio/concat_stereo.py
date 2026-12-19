"""Concatenate (2,N) stereo clips along time."""

from __future__ import annotations

import numpy as np


def concat_stereo(*clips: np.ndarray) -> np.ndarray:
    parts = []
    for c in clips:
        a = np.asarray(c, dtype=np.float32)
        if a.ndim != 2 or a.shape[0] != 2:
            raise ValueError("expected (2, N) stereo")
        parts.append(a)
    if not parts:
        return np.zeros((2, 0), dtype=np.float32)
    return np.concatenate(parts, axis=1)

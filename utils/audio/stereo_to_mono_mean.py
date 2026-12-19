"""Stereo to mono via channel mean."""

from __future__ import annotations

import numpy as np


def stereo_to_mono_mean(x: np.ndarray) -> np.ndarray:
    a = np.asarray(x, dtype=np.float32)
    if a.ndim != 2 or a.shape[1] != 2:
        raise ValueError("expected stereo shape (n, 2)")
    return (0.5 * (a[:, 0] + a[:, 1])).astype(np.float32)

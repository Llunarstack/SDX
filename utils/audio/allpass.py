"""First-order allpass delay for phaser scaffolds."""

from __future__ import annotations

import numpy as np


def allpass(x: np.ndarray, *, coeff: float = 0.7) -> np.ndarray:
    a = np.asarray(x, dtype=np.float32).reshape(-1)
    c = float(coeff)
    out = np.empty_like(a)
    prev_x = 0.0
    prev_y = 0.0
    for i, sample in enumerate(a):
        y = -c * float(sample) + prev_x + c * prev_y
        out[i] = y
        prev_x = float(sample)
        prev_y = y
    return out

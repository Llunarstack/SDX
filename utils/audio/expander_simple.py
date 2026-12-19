"""Simple downward expander below threshold."""

from __future__ import annotations

import numpy as np


def expander_simple(
    x: np.ndarray,
    threshold: float = 0.2,
    ratio: float = 2.0,
) -> np.ndarray:
    a = np.asarray(x, dtype=np.float32).reshape(-1)
    thr = abs(float(threshold))
    r = max(1.0, float(ratio))
    out = a.copy()
    for i, sample in enumerate(a):
        mag = abs(float(sample))
        if mag >= thr or mag == 0.0:
            continue
        # pull toward zero
        new_mag = mag / r
        out[i] = np.sign(sample) * new_mag
    return out.astype(np.float32)

"""One-pole DC blocker."""

from __future__ import annotations

import numpy as np


def dc_block_onepole(x: np.ndarray, r: float = 0.995) -> np.ndarray:
    a = np.asarray(x, dtype=np.float32).reshape(-1)
    if a.size == 0:
        return a.copy()
    rr = float(np.clip(r, 0.0, 0.9999))
    out = np.empty_like(a)
    prev_x = 0.0
    prev_y = 0.0
    for i, sample in enumerate(a):
        y = float(sample) - prev_x + rr * prev_y
        out[i] = y
        prev_x = float(sample)
        prev_y = y
    return out

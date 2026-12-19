"""Downward expander (noise reduction-ish)."""

from __future__ import annotations

import numpy as np


def expander(
    x: np.ndarray,
    *,
    threshold: float = 0.1,
    ratio: float = 2.0,
) -> np.ndarray:
    a = np.asarray(x, dtype=np.float32).reshape(-1)
    if ratio < 1.0:
        raise ValueError("ratio must be >= 1")
    out = np.empty_like(a)
    thr = float(threshold)
    for i, sample in enumerate(a):
        mag = abs(float(sample))
        if mag >= thr or mag < 1e-12:
            out[i] = sample
            continue
        # pull toward zero below threshold
        expanded = mag / ratio
        # actually classic expander: output = thr * (mag/thr)**ratio for mag<thr
        expanded = thr * (mag / thr) ** ratio
        gain = expanded / mag
        out[i] = sample * gain
    return out.astype(np.float32)

"""Gate using short-window RMS rather than sample peak."""

from __future__ import annotations

import numpy as np

from utils.audio.window_rms import window_rms


def rms_gate(
    x: np.ndarray,
    *,
    threshold: float = 0.02,
    window: int = 256,
    hop: int = 128,
) -> np.ndarray:
    a = np.asarray(x, dtype=np.float32).reshape(-1)
    if a.size == 0:
        return a.copy()
    env = window_rms(a, window=window, hop=hop)
    out = a.copy()
    w = max(1, int(window))
    h = max(1, int(hop))
    for i, level in enumerate(env):
        start = i * h
        stop = min(a.size, start + w)
        if float(level) < float(threshold):
            out[start:stop] = 0.0
    return out

"""Equal-power crossfade between two mono clips over fade samples."""

from __future__ import annotations

import math

import numpy as np


def crossfade_mono(a: np.ndarray, b: np.ndarray, fade: int) -> np.ndarray:
    x = np.asarray(a, dtype=np.float32).reshape(-1)
    y = np.asarray(b, dtype=np.float32).reshape(-1)
    f = max(0, min(int(fade), x.size, y.size))
    if f == 0:
        return np.concatenate([x, y]).astype(np.float32)
    head = x[:-f] if x.size > f else np.zeros(0, dtype=np.float32)
    tail = y[f:] if y.size > f else np.zeros(0, dtype=np.float32)
    t = np.linspace(0.0, 1.0, f, dtype=np.float32)
    # equal-power
    g_out = np.cos(t * 0.5 * math.pi)
    g_in = np.sin(t * 0.5 * math.pi)
    mid = x[-f:] * g_out + y[:f] * g_in
    return np.concatenate([head, mid, tail]).astype(np.float32)

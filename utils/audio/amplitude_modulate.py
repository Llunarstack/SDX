"""Multiply carrier by a unipolar modulator envelope."""

from __future__ import annotations

import numpy as np


def amplitude_modulate(carrier: np.ndarray, modulator: np.ndarray) -> np.ndarray:
    c = np.asarray(carrier, dtype=np.float32).reshape(-1)
    m = np.asarray(modulator, dtype=np.float32).reshape(-1)
    n = min(c.size, m.size)
    out = c.copy()
    out[:n] = c[:n] * m[:n]
    return out

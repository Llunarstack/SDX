"""Amplitude modulation: carrier * (1 + depth * modulator)."""

from __future__ import annotations

import numpy as np


def am_mod(carrier: np.ndarray, modulator: np.ndarray, *, depth: float = 0.5) -> np.ndarray:
    c = np.asarray(carrier, dtype=np.float32).reshape(-1)
    m = np.asarray(modulator, dtype=np.float32).reshape(-1)
    n = min(len(c), len(m))
    return (c[:n] * (1.0 + float(depth) * m[:n])).astype(np.float32)

"""Ring modulation: multiply carrier by modulator."""

from __future__ import annotations

import numpy as np


def ring_mod(carrier: np.ndarray, modulator: np.ndarray) -> np.ndarray:
    c = np.asarray(carrier, dtype=np.float32).reshape(-1)
    m = np.asarray(modulator, dtype=np.float32).reshape(-1)
    n = min(len(c), len(m))
    return (c[:n] * m[:n]).astype(np.float32)

"""Bitcrush mono to given bit depth."""

from __future__ import annotations

import numpy as np


def bitcrush(x: np.ndarray, bits: int = 8) -> np.ndarray:
    a = np.asarray(x, dtype=np.float32).reshape(-1)
    b = max(1, min(24, int(bits)))
    levels = float(2**b - 1)
    # assume input roughly in [-1,1]
    clipped = np.clip(a, -1.0, 1.0)
    q = np.round((clipped + 1.0) * 0.5 * levels) / levels
    return (q * 2.0 - 1.0).astype(np.float32)

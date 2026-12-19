"""Stereo balance (left/right gain) without changing mid level much."""

from __future__ import annotations

import numpy as np

from utils.audio.stereo import to_stereo


def balance(x: np.ndarray, *, amount: float = 0.0) -> np.ndarray:
    """``amount`` in [-1,1]: -1=left only, +1=right only."""
    st = to_stereo(x)
    amount = float(min(1.0, max(-1.0, amount)))
    l_g = 1.0 - max(0.0, amount)
    r_g = 1.0 - max(0.0, -amount)
    return np.stack([st[0] * l_g, st[1] * r_g], axis=0).astype(np.float32)

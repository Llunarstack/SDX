"""Convert stereo to mid/side and back."""

from __future__ import annotations

import numpy as np

from utils.audio.stereo import to_stereo


def to_mid_side(x: np.ndarray) -> np.ndarray:
    st = to_stereo(x)
    mid = 0.5 * (st[0] + st[1])
    side = 0.5 * (st[0] - st[1])
    return np.stack([mid, side], axis=0).astype(np.float32)


def from_mid_side(ms: np.ndarray) -> np.ndarray:
    ms = np.asarray(ms, dtype=np.float32)
    if ms.ndim != 2 or ms.shape[0] != 2:
        raise ValueError("expected (2, n) mid/side")
    left = ms[0] + ms[1]
    right = ms[0] - ms[1]
    return np.stack([left, right], axis=0).astype(np.float32)

"""Swap left/right channels."""

from __future__ import annotations

import numpy as np

from utils.audio.stereo import to_stereo


def swap_lr(x: np.ndarray) -> np.ndarray:
    st = to_stereo(x)
    return np.stack([st[1], st[0]], axis=0).astype(np.float32)

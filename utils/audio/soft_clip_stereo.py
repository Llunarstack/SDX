"""Soft-clip each channel of (2,N) stereo."""

from __future__ import annotations

import numpy as np

from utils.audio.soft_clip import soft_clip


def soft_clip_stereo(x: np.ndarray, *, drive: float = 1.0) -> np.ndarray:
    a = np.asarray(x, dtype=np.float32)
    if a.ndim != 2 or a.shape[0] != 2:
        raise ValueError("expected (2, N) stereo")
    return np.stack([soft_clip(a[0], drive=drive), soft_clip(a[1], drive=drive)], axis=0)

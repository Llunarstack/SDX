"""Hard-clip each channel of (2,N) stereo."""

from __future__ import annotations

import numpy as np

from utils.audio.hard_clip import hard_clip


def hard_clip_stereo(x: np.ndarray, *, peak: float = 1.0) -> np.ndarray:
    a = np.asarray(x, dtype=np.float32)
    if a.ndim != 2 or a.shape[0] != 2:
        raise ValueError("expected (2, N) stereo")
    return np.stack([hard_clip(a[0], peak=peak), hard_clip(a[1], peak=peak)], axis=0)

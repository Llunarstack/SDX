"""Ensure (2,N) stereo from mono or stereo."""

from __future__ import annotations

import numpy as np

from utils.audio.mono_to_stereo import mono_to_stereo


def ensure_stereo(x: np.ndarray) -> np.ndarray:
    a = np.asarray(x, dtype=np.float32)
    if a.ndim == 1:
        return mono_to_stereo(a)
    if a.ndim == 2 and a.shape[0] == 2:
        return a.copy()
    if a.ndim == 2 and a.shape[1] == 2:
        return a.T.copy()
    raise ValueError("expected mono or stereo audio")

"""Spectral flux style onset strength curve from a 1D signal via window energy diff."""

from __future__ import annotations

import numpy as np

from utils.audio.window_rms import window_rms


def onset_strength(x: np.ndarray, *, window: int = 512, hop: int = 256) -> np.ndarray:
    env = window_rms(x, window=window, hop=hop)
    if env.size < 2:
        return np.zeros_like(env)
    diff = np.diff(env, prepend=env[:1])
    return np.maximum(diff, 0.0).astype(np.float32)

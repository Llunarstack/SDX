"""Audio length in samples / seconds."""

from __future__ import annotations

import numpy as np

from utils.audio.stereo import to_mono


def n_samples(x: np.ndarray) -> int:
    return int(to_mono(x).shape[0])


def duration_sec(x: np.ndarray, *, sr: int) -> float:
    if sr <= 0:
        raise ValueError("sr must be positive")
    return float(n_samples(x)) / float(sr)

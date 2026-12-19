"""Naive pitch shift via resample + restore length (robotic, not high-quality)."""

from __future__ import annotations

import numpy as np

from utils.audio.resample_linear import resample_linear
from utils.audio.semitone_ratio import semitone_to_ratio
from utils.audio.trim_to_length import trim_to_length


def pitch_shift_naive(
    x: np.ndarray,
    *,
    semitones: float = 0.0,
    sr: int = 48000,
) -> np.ndarray:
    a = np.asarray(x, dtype=np.float32).reshape(-1)
    if a.size == 0 or abs(float(semitones)) < 1e-9:
        return a.copy()
    ratio = semitone_to_ratio(semitones)
    # Raise pitch by resampling as if playing at higher rate, then restore length.
    src_sr = int(sr)
    dst_sr = max(1, int(round(src_sr * ratio)))
    shifted = resample_linear(a, src_sr=src_sr, dst_sr=dst_sr)
    return trim_to_length(shifted, a.size, mode="center")

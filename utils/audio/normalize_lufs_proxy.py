"""Proxy loudness normalize using RMS (not true LUFS)."""

from __future__ import annotations

import math

import numpy as np

from utils.audio.rms import rms


def normalize_lufs_proxy(
    x: np.ndarray,
    *,
    target_db: float = -16.0,
    eps: float = 1e-12,
) -> np.ndarray:
    a = np.asarray(x, dtype=np.float32)
    level = max(rms(a), eps)
    current_db = 20.0 * math.log10(level)
    gain = 10.0 ** ((float(target_db) - current_db) / 20.0)
    return (a * gain).astype(np.float32)

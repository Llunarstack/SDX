"""Stereo ↔ mono helpers for stem routing."""

from __future__ import annotations

import numpy as np


def to_mono(x: np.ndarray) -> np.ndarray:
    """``(n,)`` or ``(2,n)`` / ``(n,2)`` → mono ``(n,)``."""
    a = np.asarray(x, dtype=np.float32)
    if a.ndim == 1:
        return a.copy()
    if a.ndim != 2:
        raise ValueError(f"expected 1-D or 2-D audio, got {a.shape}")
    if a.shape[0] == 2:
        return a.mean(axis=0)
    if a.shape[1] == 2:
        return a.mean(axis=1)
    if a.shape[0] == 1:
        return a[0].copy()
    if a.shape[1] == 1:
        return a[:, 0].copy()
    raise ValueError(f"cannot infer stereo layout from {a.shape}")


def to_stereo(x: np.ndarray) -> np.ndarray:
    """Return channel-first ``(2, n)`` stereo (duplicate mono)."""
    a = np.asarray(x, dtype=np.float32)
    if a.ndim == 1:
        return np.stack([a, a], axis=0)
    if a.ndim == 2 and a.shape[0] == 2:
        return a.copy()
    if a.ndim == 2 and a.shape[1] == 2:
        return a.T.copy()
    mono = to_mono(a)
    return np.stack([mono, mono], axis=0)


def pan_mono(x: np.ndarray, *, pan: float = 0.0) -> np.ndarray:
    """Pan mono to stereo; ``pan`` in [-1,1] (L…R) with equal-power."""
    mono = to_mono(x)
    pan = float(np.clip(pan, -1.0, 1.0))
    angle = (pan + 1.0) * 0.25 * np.pi  # -1→0, 0→π/4, 1→π/2
    left = mono * float(np.cos(angle))
    right = mono * float(np.sin(angle))
    return np.stack([left, right], axis=0)

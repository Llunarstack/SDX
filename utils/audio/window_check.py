"""Window function sanity checks for STFT pipelines."""

from __future__ import annotations

import numpy as np


def periodic_hann(n: int) -> np.ndarray:
    """Periodic Hann of length ``n`` (COLA at hop ``n//2`` for amplitude OLA)."""
    if n <= 0:
        raise ValueError("n must be positive")
    k = np.arange(n, dtype=np.float64)
    return 0.5 - 0.5 * np.cos(2.0 * np.pi * k / n)


def cola_gain(window: np.ndarray, *, hop: int, squared: bool = False) -> float:
    """Mean overlap-add gain for a real window and hop."""
    w = np.asarray(window, dtype=np.float64)
    if hop <= 0:
        raise ValueError("hop must be positive")
    contrib = w * w if squared else w
    acc = np.zeros(len(w) + hop * 8, dtype=np.float64)
    for i in range(0, len(acc) - len(w) + 1, hop):
        acc[i : i + len(w)] += contrib
    mid = acc[len(w) : len(acc) - len(w)]
    if mid.size == 0:
        return float(acc.mean())
    return float(mid.mean())


def is_cola(window: np.ndarray, *, hop: int, tol: float = 1e-3, squared: bool = False) -> bool:
    """True when overlap-add of ``window`` (or ``window**2`` if ``squared``) is nearly constant."""
    w = np.asarray(window, dtype=np.float64)
    if hop <= 0 or hop > len(w):
        return False
    contrib = w * w if squared else w
    acc = np.zeros(len(w) + hop * 8, dtype=np.float64)
    for i in range(0, len(acc) - len(w) + 1, hop):
        acc[i : i + len(w)] += contrib
    start = len(w)
    region = acc[start : start + max(hop, len(w) // 2)]
    if region.size == 0:
        return False
    return float(region.std()) <= tol * max(float(region.mean()), 1e-8)

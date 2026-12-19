"""Pad or truncate mono audio to an exact sample count."""

from __future__ import annotations

import numpy as np


def trim_to_length(x: np.ndarray, n: int, *, mode: str = "center") -> np.ndarray:
    a = np.asarray(x, dtype=np.float32).reshape(-1)
    if n < 0:
        raise ValueError("n must be >= 0")
    if len(a) == n:
        return a.copy()
    if len(a) > n:
        if mode == "start":
            return a[:n].copy()
        if mode == "end":
            return a[-n:].copy()
        start = (len(a) - n) // 2
        return a[start : start + n].copy()
    out = np.zeros(n, dtype=np.float32)
    if mode == "start":
        out[: len(a)] = a
    elif mode == "end":
        out[-len(a) :] = a
    else:
        start = (n - len(a)) // 2
        out[start : start + len(a)] = a
    return out

"""Exponential fade in/out on a mono waveform."""

from __future__ import annotations

import numpy as np


def fade_exp(
    x: np.ndarray,
    *,
    fade_in: int = 0,
    fade_out: int = 0,
) -> np.ndarray:
    a = np.asarray(x, dtype=np.float32).copy().reshape(-1)
    n = a.size
    fi = max(0, min(int(fade_in), n))
    fo = max(0, min(int(fade_out), n))
    if fi > 0:
        t = np.linspace(0.0, 1.0, fi, dtype=np.float32)
        a[:fi] *= t * t
    if fo > 0:
        t = np.linspace(1.0, 0.0, fo, dtype=np.float32)
        a[-fo:] *= t * t
    return a

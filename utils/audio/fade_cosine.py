"""Raised-cosine (equal-power style) fade in/out."""

from __future__ import annotations

import numpy as np


def fade_cosine(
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
        t = np.linspace(0.0, np.pi / 2, fi, dtype=np.float32)
        a[:fi] *= np.sin(t)
    if fo > 0:
        t = np.linspace(0.0, np.pi / 2, fo, dtype=np.float32)
        a[-fo:] *= np.cos(t)
    return a

"""Apply linear fade in/out to (2,N) stereo."""

from __future__ import annotations

import numpy as np


def fade_stereo(
    x: np.ndarray,
    *,
    fade_in: int = 0,
    fade_out: int = 0,
) -> np.ndarray:
    a = np.asarray(x, dtype=np.float32).copy()
    if a.ndim != 2 or a.shape[0] != 2:
        raise ValueError("expected (2, N) stereo")
    n = a.shape[1]
    fi = max(0, min(int(fade_in), n))
    fo = max(0, min(int(fade_out), n))
    if fi > 0:
        a[:, :fi] *= np.linspace(0.0, 1.0, fi, dtype=np.float32)
    if fo > 0:
        a[:, -fo:] *= np.linspace(1.0, 0.0, fo, dtype=np.float32)
    return a

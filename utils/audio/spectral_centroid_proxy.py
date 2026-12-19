"""Proxy spectral centroid via zero-cross rate * nyquist heuristic."""

from __future__ import annotations

import numpy as np

from utils.audio.zero_cross_rate import zero_cross_rate


def spectral_centroid_proxy(x: np.ndarray, *, sr: float = 48000.0) -> float:
    """Rough brightness proxy — not a true FFT centroid."""
    zcr = zero_cross_rate(x)
    return float(zcr) * float(sr) * 0.5

"""Per-channel and mean RMS of (2,N) stereo."""

from __future__ import annotations

import numpy as np

from utils.audio.rms import rms


def rms_stereo(x: np.ndarray) -> tuple[float, float, float]:
    a = np.asarray(x, dtype=np.float32)
    if a.ndim != 2 or a.shape[0] != 2:
        raise ValueError("expected (2, N) stereo")
    l_rms = rms(a[0])
    r_rms = rms(a[1])
    return l_rms, r_rms, 0.5 * (l_rms + r_rms)

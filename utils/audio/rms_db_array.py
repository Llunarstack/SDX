"""Convert a linear RMS curve to dB."""

from __future__ import annotations

import numpy as np


def rms_db_array(rms_curve: np.ndarray, *, eps: float = 1e-12) -> np.ndarray:
    a = np.asarray(rms_curve, dtype=np.float32)
    return (20.0 * np.log10(np.maximum(a, eps))).astype(np.float32)

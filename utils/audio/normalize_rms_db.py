"""Normalize audio to a target RMS dBFS."""

from __future__ import annotations

import numpy as np

from utils.audio.db_gain import db_to_lin
from utils.audio.peak_normalize import rms_normalize
from utils.audio.rms_db import rms_dbfs


def normalize_rms_db(x: np.ndarray, *, target_db: float = -18.0) -> np.ndarray:
    current = rms_dbfs(x)
    if not np.isfinite(current):
        return np.asarray(x, dtype=np.float32).copy()
    # convert target dB to linear rms
    target_rms = db_to_lin(target_db)
    return rms_normalize(x, target_rms=target_rms)

"""Apply gain in dB to mono samples."""

from __future__ import annotations

import numpy as np

from utils.audio.db_to_rms import db_to_rms


def apply_gain_db(x: np.ndarray, db: float) -> np.ndarray:
    a = np.asarray(x, dtype=np.float32).reshape(-1)
    return (a * float(db_to_rms(db))).astype(np.float32)

"""Apply dB gain to float audio."""

from __future__ import annotations

import numpy as np


def db_to_lin(db: float) -> float:
    return float(10.0 ** (db / 20.0))


def apply_db_gain(x: np.ndarray, db: float) -> np.ndarray:
    return (np.asarray(x, dtype=np.float32) * db_to_lin(db)).astype(np.float32)

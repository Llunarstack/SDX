"""Normalize audio so peak reaches a target dBFS."""

from __future__ import annotations

import numpy as np

from utils.audio.db_gain import db_to_lin
from utils.audio.peak_normalize import peak_normalize


def normalize_peak_db(x: np.ndarray, *, target_db: float = -1.0) -> np.ndarray:
    peak = db_to_lin(target_db)
    return peak_normalize(x, peak=peak)

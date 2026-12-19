"""Alias for noise_gate with friendlier name."""

from __future__ import annotations

import numpy as np

from utils.audio.noise_gate import noise_gate


def gate(x: np.ndarray, *, thresh: float = 0.02, hold: int = 0) -> np.ndarray:
    return noise_gate(x, thresh=thresh, hold=hold)

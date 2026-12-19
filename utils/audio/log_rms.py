"""Log RMS in natural units (not dB)."""

from __future__ import annotations

import math

import numpy as np

from utils.audio.rms import rms


def log_rms(x: np.ndarray, *, eps: float = 1e-12) -> float:
    return math.log(max(rms(x), eps))

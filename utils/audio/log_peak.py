"""Log of peak amplitude."""

from __future__ import annotations

import math

import numpy as np

from utils.audio.peak import peak


def log_peak(x: np.ndarray, *, eps: float = 1e-12) -> float:
    return math.log(max(peak(x), eps))

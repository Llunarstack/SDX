"""Peak amplitude in dBFS."""

from __future__ import annotations

import math

import numpy as np

from utils.audio.peak import peak


def peak_db(x: np.ndarray, *, eps: float = 1e-12) -> float:
    return 20.0 * math.log10(max(peak(x), eps))

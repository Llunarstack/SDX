"""Crest factor = peak / RMS."""

from __future__ import annotations

import numpy as np

from utils.audio.peak import peak
from utils.audio.rms import rms


def crest_factor(x: np.ndarray, *, eps: float = 1e-12) -> float:
    return float(peak(x) / max(rms(x), eps))

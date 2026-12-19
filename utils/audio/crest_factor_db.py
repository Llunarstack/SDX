"""Crest factor in dB: 20*log10(peak/rms)."""

from __future__ import annotations

import math

import numpy as np

from utils.audio.peak_to_rms import peak_to_rms


def crest_factor_db(x: np.ndarray, eps: float = 1e-12) -> float:
    ratio = peak_to_rms(x, eps=eps)
    return 20.0 * math.log10(max(ratio, float(eps)))

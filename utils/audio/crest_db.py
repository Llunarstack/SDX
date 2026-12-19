"""Crest factor in dB (peak/RMS)."""

from __future__ import annotations

import math

import numpy as np

from utils.audio.crest import crest_factor


def crest_db(x: np.ndarray, *, eps: float = 1e-12) -> float:
    c = max(crest_factor(x, eps=eps), eps)
    return 20.0 * math.log10(c)

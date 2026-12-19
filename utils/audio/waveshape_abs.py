"""Absolute-value waveshaper (full-wave)."""

from __future__ import annotations

import numpy as np

from utils.audio.rectify_full import rectify_full


def waveshape_abs(x: np.ndarray) -> np.ndarray:
    return rectify_full(x)

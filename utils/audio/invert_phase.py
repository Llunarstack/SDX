"""Invert polarity of a waveform."""

from __future__ import annotations

import numpy as np


def invert_phase(x: np.ndarray) -> np.ndarray:
    return (-np.asarray(x, dtype=np.float32)).astype(np.float32)

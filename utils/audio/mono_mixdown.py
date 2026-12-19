"""Alias for ensure_mono."""

from __future__ import annotations

import numpy as np

from utils.audio.mix_to_mono_file import ensure_mono


def mono_mixdown(x: np.ndarray) -> np.ndarray:
    return ensure_mono(x)

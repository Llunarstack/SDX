"""Alias for reverse_audio."""

from __future__ import annotations

import numpy as np

from utils.audio.reverse_audio import reverse_audio


def flip_signal(x: np.ndarray) -> np.ndarray:
    return reverse_audio(x)

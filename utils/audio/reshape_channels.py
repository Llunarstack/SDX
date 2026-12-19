"""Force channel-first stereo layout ``(2, n)`` or mono ``(n,)``."""

from __future__ import annotations

import numpy as np

from utils.audio.stereo import to_mono, to_stereo


def as_mono(x: np.ndarray) -> np.ndarray:
    return to_mono(x)


def as_stereo(x: np.ndarray) -> np.ndarray:
    return to_stereo(x)

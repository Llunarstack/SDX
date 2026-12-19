"""Mix channel-first or interleaved audio to mono float32 (in-memory)."""

from __future__ import annotations

import numpy as np

from utils.audio.stereo import to_mono


def ensure_mono(x: np.ndarray) -> np.ndarray:
    return to_mono(x).astype(np.float32)

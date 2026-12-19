"""Mono → stereo with pan law gains."""

from __future__ import annotations

import numpy as np

from utils.audio.pan_law import pan_gains
from utils.audio.stereo import to_mono


def mono_to_stereo_pan(x: np.ndarray, *, pan: float = 0.0) -> np.ndarray:
    mono = to_mono(x)
    l_g, r_g = pan_gains(pan)
    return np.stack([mono * l_g, mono * r_g], axis=0).astype(np.float32)

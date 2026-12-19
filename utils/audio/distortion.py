"""Waveshaping distortion via soft clip with drive."""

from __future__ import annotations

import numpy as np

from utils.audio.soft_clip import soft_clip


def distortion(x: np.ndarray, *, drive: float = 3.0, mix: float = 1.0) -> np.ndarray:
    a = np.asarray(x, dtype=np.float32).reshape(-1)
    wet = soft_clip(a, drive=drive)
    mix = float(min(1.0, max(0.0, mix)))
    return ((1.0 - mix) * a + mix * wet).astype(np.float32)

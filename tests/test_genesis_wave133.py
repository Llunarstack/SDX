"""Genesis wave 133: Griffin–Lim spectrogram invert."""

from __future__ import annotations

import numpy as np
from training.audio_invert import griffin_lim
from training.audio_spectrogram import magnitude_spectrogram


def test_griffin_lim_roundtrip_shape():
    t = np.linspace(0, 1, 4096, dtype=np.float32)
    x = np.sin(2 * np.pi * 220 * t)
    mag = magnitude_spectrogram(x, frame=256, hop=128)
    y = griffin_lim(mag, frame=256, hop=128, iters=4)
    assert y.ndim == 1 and y.shape[0] > 256
    # reconstructed energy should be non-trivial
    assert float(np.sqrt(np.mean(y * y))) > 1e-4

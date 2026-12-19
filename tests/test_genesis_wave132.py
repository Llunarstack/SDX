"""Genesis wave 132: audio spectrogram helpers."""

from __future__ import annotations

import numpy as np
from training.audio_spectrogram import magnitude_spectrogram, pad_spectrogram


def test_spectrogram():
    from training.audio_dit_hooks import batch_from_waveforms

    t = np.linspace(0, 1, 2048, dtype=np.float32)
    x = np.sin(2 * np.pi * 8 * t)
    mag = magnitude_spectrogram(x, frame=256, hop=128)
    assert mag.ndim == 2 and mag.shape[0] > 1
    padded = pad_spectrogram(mag, freq=64, time=32)
    assert padded.shape == (64, 32)
    batch = batch_from_waveforms([x, x], freq=32, time=32)
    assert batch.spec.shape[0] == 2 and batch.spec.shape[1] == 2

"""Genesis wave 138: mel spectrogram helpers."""

from __future__ import annotations

import numpy as np
from training.audio_mel import hz_to_mel, mel_filterbank, mel_spectrogram, mel_to_hz
from training.audio_spectrogram import magnitude_spectrogram


def test_mel_round_trip_hz():
    hz = np.array([100.0, 1000.0, 8000.0])
    back = mel_to_hz(hz_to_mel(hz))
    assert np.allclose(back, hz, rtol=1e-4)


def test_mel_spectrogram_shape():
    t = np.linspace(0, 1, 2048, dtype=np.float32)
    x = np.sin(2 * np.pi * 440 * t)
    mag = magnitude_spectrogram(x, frame=256, hop=128)
    fb = mel_filterbank(n_mels=24, n_fft=256, sr=22050)
    assert fb.shape == (24, 129)
    mel = mel_spectrogram(mag, n_mels=24, n_fft=256, sr=22050)
    assert mel.shape[0] == 24 and mel.shape[1] == mag.shape[1]
    assert float(mel.sum()) > 0

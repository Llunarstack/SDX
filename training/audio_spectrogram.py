"""Spectrogram helpers for AudioDiT training hooks (numpy STFT-ish)."""

from __future__ import annotations

import numpy as np


def frame_signal(x: np.ndarray, *, frame: int = 256, hop: int = 128) -> np.ndarray:
    x = np.asarray(x, dtype=np.float32).reshape(-1)
    if len(x) < frame:
        x = np.pad(x, (0, frame - len(x)))
    n = 1 + (len(x) - frame) // hop
    out = np.stack([x[i * hop : i * hop + frame] for i in range(n)], axis=0)
    return out


def magnitude_spectrogram(x: np.ndarray, *, frame: int = 256, hop: int = 128) -> np.ndarray:
    """Return (F, T) magnitude via windowed rFFT."""
    frames = frame_signal(x, frame=frame, hop=hop)
    window = np.hanning(frame).astype(np.float32)
    spec = np.fft.rfft(frames * window[None, :], axis=1)
    mag = np.abs(spec).T.astype(np.float32)  # F, T
    return mag


def pad_spectrogram(mag: np.ndarray, *, freq: int, time: int) -> np.ndarray:
    f, t = mag.shape
    out = np.zeros((freq, time), dtype=np.float32)
    out[: min(f, freq), : min(t, time)] = mag[: min(f, freq), : min(t, time)]
    return out

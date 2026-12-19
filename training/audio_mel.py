"""Mel-filterbank helpers for AudioDiT training patches (numpy only)."""

from __future__ import annotations

import numpy as np


def hz_to_mel(hz: np.ndarray | float) -> np.ndarray:
    hz = np.asarray(hz, dtype=np.float64)
    return 2595.0 * np.log10(1.0 + hz / 700.0)


def mel_to_hz(mel: np.ndarray | float) -> np.ndarray:
    mel = np.asarray(mel, dtype=np.float64)
    return 700.0 * (10.0 ** (mel / 2595.0) - 1.0)


def mel_filterbank(
    *,
    n_mels: int = 32,
    n_fft: int = 256,
    sr: int = 22050,
    fmin: float = 20.0,
    fmax: float | None = None,
) -> np.ndarray:
    """Return ``(n_mels, n_fft//2+1)`` triangular mel weights."""
    fmax = float(sr // 2 if fmax is None else fmax)
    n_freqs = n_fft // 2 + 1
    mels = np.linspace(hz_to_mel(fmin), hz_to_mel(fmax), n_mels + 2)
    hz = mel_to_hz(mels)
    bins = np.floor((n_fft + 1) * hz / sr).astype(int)
    bins = np.clip(bins, 0, n_freqs - 1)
    fb = np.zeros((n_mels, n_freqs), dtype=np.float32)
    for i in range(n_mels):
        left, center, right = bins[i], bins[i + 1], bins[i + 2]
        if center == left:
            center = min(left + 1, n_freqs - 1)
        if right == center:
            right = min(center + 1, n_freqs - 1)
        for j in range(left, center):
            fb[i, j] = (j - left) / max(center - left, 1)
        for j in range(center, right):
            fb[i, j] = (right - j) / max(right - center, 1)
    return fb


def mel_spectrogram(
    mag: np.ndarray,
    *,
    n_mels: int = 32,
    n_fft: int | None = None,
    sr: int = 22050,
) -> np.ndarray:
    """Project magnitude ``(F,T)`` through a mel filterbank → ``(n_mels, T)``."""
    mag = np.asarray(mag, dtype=np.float32)
    f_bins = mag.shape[0]
    n_fft = n_fft or 2 * (f_bins - 1)
    fb = mel_filterbank(n_mels=n_mels, n_fft=n_fft, sr=sr)
    if fb.shape[1] != f_bins:
        # trim or pad filterbank to match
        out_fb = np.zeros((n_mels, f_bins), dtype=np.float32)
        m = min(fb.shape[1], f_bins)
        out_fb[:, :m] = fb[:, :m]
        fb = out_fb
    return fb @ mag

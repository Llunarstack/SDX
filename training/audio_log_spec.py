"""Log-magnitude spectrogram compression for AudioDiT inputs."""

from __future__ import annotations

import numpy as np


def log_magnitude(mag: np.ndarray, *, floor: float = 1e-5, scale: float = 1.0) -> np.ndarray:
    """``log(max(mag, floor))`` scaled; returns float32."""
    mag = np.asarray(mag, dtype=np.float32)
    return (scale * np.log(np.maximum(mag, floor))).astype(np.float32)


def exp_magnitude(log_mag: np.ndarray, *, scale: float = 1.0) -> np.ndarray:
    """Inverse of :func:`log_magnitude` (ignores the floor)."""
    log_mag = np.asarray(log_mag, dtype=np.float32)
    return np.exp(log_mag / max(scale, 1e-8)).astype(np.float32)


def normalize_spec(mag: np.ndarray, *, eps: float = 1e-6) -> tuple[np.ndarray, float, float]:
    """Z-score normalize; returns ``(normed, mean, std)``."""
    mag = np.asarray(mag, dtype=np.float32)
    mean = float(mag.mean())
    std = float(mag.std())
    std = max(std, eps)
    return ((mag - mean) / std).astype(np.float32), mean, std

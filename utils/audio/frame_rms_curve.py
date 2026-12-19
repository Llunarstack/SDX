"""Frame-wise RMS curve for loudness / onset alignment plots."""

from __future__ import annotations

import numpy as np

from utils.audio.onset import frame_energy


def rms_curve(x: np.ndarray, *, frame: int = 512, hop: int = 256) -> np.ndarray:
    return frame_energy(x, frame=frame, hop=hop)


def smooth_curve(y: np.ndarray, *, win: int = 5) -> np.ndarray:
    y = np.asarray(y, dtype=np.float32)
    if win <= 1 or y.size == 0:
        return y.copy()
    k = np.ones(win, dtype=np.float32) / float(win)
    return np.convolve(y, k, mode="same").astype(np.float32)

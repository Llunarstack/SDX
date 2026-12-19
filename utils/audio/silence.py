"""Silence / trim helpers for audio stems before AudioDiT batching."""

from __future__ import annotations

import numpy as np


def is_silent(x: np.ndarray, *, rms_thresh: float = 1e-3) -> bool:
    x = np.asarray(x, dtype=np.float32).reshape(-1)
    if x.size == 0:
        return True
    return float(np.sqrt(np.mean(x * x))) < rms_thresh


def trim_silence(
    x: np.ndarray,
    *,
    rms_thresh: float = 1e-3,
    frame: int = 512,
    hop: int = 256,
    pad_frames: int = 1,
) -> np.ndarray:
    """Drop leading/trailing low-energy frames; keep ``pad_frames`` of margin."""
    x = np.asarray(x, dtype=np.float32).reshape(-1)
    if x.size < frame:
        return x.copy()
    n = 1 + (len(x) - frame) // hop
    energies = []
    for i in range(n):
        chunk = x[i * hop : i * hop + frame]
        energies.append(float(np.sqrt(np.mean(chunk * chunk) + 1e-12)))
    active = [i for i, e in enumerate(energies) if e >= rms_thresh]
    if not active:
        return x[:0].copy()
    start = max(0, active[0] - pad_frames) * hop
    end = min(len(x), active[-1] * hop + frame + pad_frames * hop)
    return x[start:end].copy()

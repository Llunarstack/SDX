"""Cheap pinkish noise via integrated white (leaky)."""

from __future__ import annotations

import numpy as np

from utils.audio.noise_white import noise_white


def noise_pinkish(n: int, amp: float = 1.0, seed: int | None = None, leak: float = 0.99) -> np.ndarray:
    white = noise_white(n, amp=1.0, seed=seed)
    if white.size == 0:
        return white
    out = np.empty_like(white)
    acc = 0.0
    a = float(np.clip(leak, 0.0, 0.9999))
    for i, sample in enumerate(white):
        acc = a * acc + float(sample)
        out[i] = acc
    peak = float(np.max(np.abs(out))) if out.size else 0.0
    if peak > 1e-12:
        out = out * (float(amp) / peak)
    return out.astype(np.float32)

"""Brown(ian) noise via integrated white noise (leaky)."""

from __future__ import annotations

import numpy as np

from utils.audio.noise_white import white_noise


def brown_noise(*, n: int, amp: float = 0.5, seed: int = 0, leak: float = 0.02) -> np.ndarray:
    if n < 0:
        raise ValueError("n must be >= 0")
    w = white_noise(n=n, amp=1.0, seed=seed)
    out = np.zeros(n, dtype=np.float64)
    acc = 0.0
    for i, sample in enumerate(w):
        acc = (1.0 - leak) * acc + float(sample)
        out[i] = acc
    out -= out.mean()
    peak = np.max(np.abs(out)) + 1e-12
    return (out / peak * amp).astype(np.float32)

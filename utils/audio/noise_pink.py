"""Approximate pink noise via Voss-McCartney-ish stacked white octaves (scaffold)."""

from __future__ import annotations

import numpy as np

from utils.audio.noise_white import white_noise


def pink_noise(*, n: int, amp: float = 0.5, seed: int = 0, octaves: int = 6) -> np.ndarray:
    if n < 0:
        raise ValueError("n must be >= 0")
    acc = np.zeros(n, dtype=np.float64)
    for o in range(max(1, octaves)):
        hold = 2**o
        w = white_noise(n=n, amp=1.0, seed=seed + o)
        # sample-and-hold coarsening
        for i in range(0, n, hold):
            acc[i : i + hold] += w[i]
    acc -= acc.mean()
    peak = np.max(np.abs(acc)) + 1e-12
    return (acc / peak * amp).astype(np.float32)

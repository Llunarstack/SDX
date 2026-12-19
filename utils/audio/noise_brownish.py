"""Cheap brownish noise via double-integrated white."""

from __future__ import annotations

import numpy as np

from utils.audio.noise_pinkish import noise_pinkish


def noise_brownish(n: int, amp: float = 1.0, seed: int | None = None) -> np.ndarray:
    # integrate pinkish once more
    pink = noise_pinkish(n, amp=1.0, seed=seed, leak=0.995)
    if pink.size == 0:
        return pink
    out = np.cumsum(pink).astype(np.float32)
    peak = float(np.max(np.abs(out))) if out.size else 0.0
    if peak > 1e-12:
        out = out * (float(amp) / peak)
    return out.astype(np.float32)

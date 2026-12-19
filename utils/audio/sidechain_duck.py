"""Duck signal by envelope of sidechain (gain = 1 - amount*env)."""

from __future__ import annotations

import numpy as np

from utils.audio.envelope_follower import envelope_follower


def sidechain_duck(
    x: np.ndarray,
    sidechain: np.ndarray,
    amount: float = 0.8,
    attack: float = 0.05,
    release: float = 0.2,
) -> np.ndarray:
    a = np.asarray(x, dtype=np.float32).reshape(-1)
    s = np.asarray(sidechain, dtype=np.float32).reshape(-1)
    n = min(a.size, s.size)
    if n == 0:
        return a.copy()
    env = envelope_follower(s[:n], attack=attack, release=release)
    peak = float(np.max(env)) if env.size else 0.0
    if peak > 1e-12:
        env = env / peak
    gain = 1.0 - float(np.clip(amount, 0.0, 1.0)) * env
    return (a[:n] * gain).astype(np.float32)

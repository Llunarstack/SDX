"""Sidechain duck: reduce carrier when key envelope is high."""

from __future__ import annotations

import numpy as np

from utils.audio.envelope_follower import envelope_follower


def sidechain(
    carrier: np.ndarray,
    key: np.ndarray,
    *,
    sr: int = 22050,
    amount: float = 0.8,
    attack: float = 0.01,
    release: float = 0.1,
) -> np.ndarray:
    c = np.asarray(carrier, dtype=np.float32).reshape(-1)
    k = np.asarray(key, dtype=np.float32).reshape(-1)
    n = min(len(c), len(k))
    env = envelope_follower(k[:n], attack=attack, release=release, sr=sr)
    peak = float(env.max()) + 1e-8
    gain = 1.0 - float(amount) * (env / peak)
    return (c[:n] * gain).astype(np.float32)

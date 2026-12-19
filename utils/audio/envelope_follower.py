"""Simple peak envelope follower (abs + one-pole)."""

from __future__ import annotations

import numpy as np


def envelope_follower(x: np.ndarray, attack: float = 0.01, release: float = 0.1) -> np.ndarray:
    a = np.abs(np.asarray(x, dtype=np.float32).reshape(-1))
    if a.size == 0:
        return a.copy()
    atk = float(np.clip(attack, 1e-6, 1.0))
    rel = float(np.clip(release, 1e-6, 1.0))
    out = np.empty_like(a)
    env = 0.0
    for i, sample in enumerate(a):
        coef = atk if sample > env else rel
        env = env + coef * (float(sample) - env)
        out[i] = env
    return out

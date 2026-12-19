"""Apply a simple ADSR amplitude envelope to a mono buffer."""

from __future__ import annotations

import numpy as np


def envelope_adsr(
    x: np.ndarray,
    *,
    attack: int = 64,
    decay: int = 64,
    sustain: float = 0.7,
    release: int = 128,
) -> np.ndarray:
    a = np.asarray(x, dtype=np.float32).reshape(-1).copy()
    n = a.size
    if n == 0:
        return a
    at = max(0, min(int(attack), n))
    dc = max(0, min(int(decay), n - at))
    rel = max(0, min(int(release), n))
    sus = float(min(1.0, max(0.0, sustain)))
    env = np.ones(n, dtype=np.float32) * sus
    if at > 0:
        env[:at] = np.linspace(0.0, 1.0, at, dtype=np.float32)
    if dc > 0:
        env[at : at + dc] = np.linspace(1.0, sus, dc, dtype=np.float32)
    if rel > 0:
        env[-rel:] = np.linspace(env[-rel] if rel < n else sus, 0.0, rel, dtype=np.float32)
    return a * env

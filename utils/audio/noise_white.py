"""White noise mono samples in [-amp, amp]."""

from __future__ import annotations

import numpy as np


def noise_white(n: int, amp: float = 1.0, seed: int | None = None) -> np.ndarray:
    length = max(0, int(n))
    rng = np.random.default_rng(seed)
    return (rng.uniform(-1.0, 1.0, size=length) * float(amp)).astype(np.float32)

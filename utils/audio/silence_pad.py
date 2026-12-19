"""Pad mono audio with leading/trailing silence."""

from __future__ import annotations

import numpy as np


def silence_pad(x: np.ndarray, *, lead: int = 0, trail: int = 0) -> np.ndarray:
    a = np.asarray(x, dtype=np.float32).reshape(-1)
    if lead < 0 or trail < 0:
        raise ValueError("lead/trail must be >= 0")
    return np.concatenate(
        [np.zeros(lead, dtype=np.float32), a, np.zeros(trail, dtype=np.float32)]
    ).astype(np.float32)

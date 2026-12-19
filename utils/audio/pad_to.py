"""Pad or trim mono to exact length (end pad with zeros)."""

from __future__ import annotations

import numpy as np

from utils.audio.trim_to_length import trim_to_length


def pad_to(x: np.ndarray, n: int) -> np.ndarray:
    return trim_to_length(x, int(n), mode="start")

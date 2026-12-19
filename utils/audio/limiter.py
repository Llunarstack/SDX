"""Brickwall-ish limiter using compressor with high ratio."""

from __future__ import annotations

import numpy as np

from utils.audio.compressor import compressor


def limiter(x: np.ndarray, *, ceiling: float = 0.95) -> np.ndarray:
    return compressor(x, threshold=ceiling, ratio=100.0, makeup=1.0)

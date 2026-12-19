"""Compose a list of unary audio FX callables."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np

AudioFx = Callable[[np.ndarray], np.ndarray]


def fx_chain(x: np.ndarray, *effects: AudioFx) -> np.ndarray:
    y = np.asarray(x, dtype=np.float32)
    for fx in effects:
        y = np.asarray(fx(y), dtype=np.float32)
    return y

"""Fade-in / fade-out convenience wrappers."""

from __future__ import annotations

import numpy as np

from utils.audio.fade import apply_fade


def fade_in(x: np.ndarray, *, samples: int, curve: str = "linear") -> np.ndarray:
    return apply_fade(x, fade_in=samples, fade_out=0, curve=curve)


def fade_out(x: np.ndarray, *, samples: int, curve: str = "linear") -> np.ndarray:
    return apply_fade(x, fade_in=0, fade_out=samples, curve=curve)

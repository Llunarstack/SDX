"""Sidechain duck with attack and release in seconds: a wrapper over sidechain_duck.

sidechain_duck's envelope follower takes per-sample smoothing coefficients, so time
constants are converted with ``1 - exp(-1 / (seconds * sr))``.
"""

from __future__ import annotations

import math

import numpy as np

from utils.audio.sidechain_duck import sidechain_duck


def _coef(seconds: float, sr: int) -> float:
    return 1.0 - math.exp(-1.0 / max(float(seconds) * float(sr), 1e-9))


def sidechain(
    carrier: np.ndarray,
    key: np.ndarray,
    *,
    sr: int = 22050,
    amount: float = 0.8,
    attack: float = 0.01,
    release: float = 0.1,
) -> np.ndarray:
    return sidechain_duck(carrier, key, amount=amount, attack=_coef(attack, sr), release=_coef(release, sr))

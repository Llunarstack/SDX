"""Linear / equal-power fades for stem edges."""

from __future__ import annotations

import numpy as np


def fade_envelope(
    n: int,
    *,
    fade_in: int = 0,
    fade_out: int = 0,
    curve: str = "linear",
) -> np.ndarray:
    """Return multiplicative envelope of length ``n`` in [0,1]."""
    if n < 0:
        raise ValueError("n must be >= 0")
    env = np.ones(n, dtype=np.float32)
    fade_in = min(max(0, fade_in), n)
    fade_out = min(max(0, fade_out), n)
    if fade_in:
        ramp = np.linspace(0.0, 1.0, fade_in, dtype=np.float32)
        if curve == "equal_power":
            ramp = np.sin(ramp * (np.pi / 2.0)).astype(np.float32)
        elif curve != "linear":
            raise ValueError(f"unknown curve {curve!r}")
        env[:fade_in] *= ramp
    if fade_out:
        ramp = np.linspace(1.0, 0.0, fade_out, dtype=np.float32)
        if curve == "equal_power":
            ramp = np.sin(ramp * (np.pi / 2.0)).astype(np.float32)
        env[-fade_out:] *= ramp
    return env


def apply_fade(x: np.ndarray, *, fade_in: int = 0, fade_out: int = 0, curve: str = "linear") -> np.ndarray:
    x = np.asarray(x, dtype=np.float32)
    env = fade_envelope(x.shape[-1], fade_in=fade_in, fade_out=fade_out, curve=curve)
    return x * env

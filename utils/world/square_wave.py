"""Square wave period-1: 1 on [0,0.5), -1 on [0.5,1)."""

from __future__ import annotations

from utils.world.mod_positive import mod_positive


def square_wave(x: float) -> float:
    t = mod_positive(float(x), 1.0)
    return 1.0 if t < 0.5 else -1.0

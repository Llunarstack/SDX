"""Triangle wave period-1 in [0,1] peaking at 0.5."""

from __future__ import annotations

from utils.world.mod_positive import mod_positive


def triangle(x: float) -> float:
    t = mod_positive(float(x), 1.0)
    return 2.0 * t if t < 0.5 else 2.0 * (1.0 - t)

"""Project vector a onto vector b (2D)."""

from __future__ import annotations

from utils.world.dot2 import dot2
from utils.world.length2 import length2


def project2(ax: float, ay: float, bx: float, by: float, eps: float = 1e-12) -> tuple[float, float]:
    bb = length2(bx, by)
    if bb <= float(eps):
        return 0.0, 0.0
    scale = dot2(ax, ay, bx, by) / (bb * bb)
    return float(bx) * scale, float(by) * scale

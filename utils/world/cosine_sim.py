"""Cosine similarity of two 2D vectors (ax,ay) vs (bx,by)."""

from __future__ import annotations

import math


def cosine_sim(ax: float, ay: float, bx: float, by: float, eps: float = 1e-12) -> float:
    na = math.hypot(float(ax), float(ay))
    nb = math.hypot(float(bx), float(by))
    if na <= float(eps) or nb <= float(eps):
        return 0.0
    return (float(ax) * float(bx) + float(ay) * float(by)) / (na * nb)

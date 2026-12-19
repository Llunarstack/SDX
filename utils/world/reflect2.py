"""Reflect vector a across vector b (2D)."""

from __future__ import annotations

from utils.world.project2 import project2


def reflect2(ax: float, ay: float, bx: float, by: float) -> tuple[float, float]:
    px, py = project2(ax, ay, bx, by)
    return 2.0 * px - float(ax), 2.0 * py - float(ay)

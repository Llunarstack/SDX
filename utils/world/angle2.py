"""Signed angle from a to b in radians via atan2 of cross/dot."""

from __future__ import annotations

import math

from utils.world.cross2 import cross2
from utils.world.dot2 import dot2


def angle2(ax: float, ay: float, bx: float, by: float) -> float:
    return math.atan2(cross2(ax, ay, bx, by), dot2(ax, ay, bx, by))

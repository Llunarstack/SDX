"""3D Euclidean length."""

from __future__ import annotations

import math


def hypot3(x: float, y: float, z: float) -> float:
    return math.sqrt(float(x) * float(x) + float(y) * float(y) + float(z) * float(z))

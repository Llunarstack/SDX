"""Population standard deviation."""

from __future__ import annotations

import math
from collections.abc import Iterable

from utils.world.variance import variance


def stdev(values: Iterable[float]) -> float:
    return math.sqrt(variance(values))

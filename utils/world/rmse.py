"""Root mean squared error for two scalars."""

from __future__ import annotations

import math

from utils.world.mse import mse


def rmse(pred: float, target: float) -> float:
    return math.sqrt(mse(pred, target))

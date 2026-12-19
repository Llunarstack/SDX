"""Genesis wave 492: lgamma."""

from __future__ import annotations

import math

from utils.world.lgamma import lgamma


def test_lgamma():
    assert abs(lgamma(5.0) - math.log(24.0)) < 1e-9

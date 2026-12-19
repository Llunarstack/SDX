"""Genesis wave 420: exp."""

from __future__ import annotations

import math

from utils.world.exp import exp


def test_exp():
    assert abs(exp(0) - 1) < 1e-9
    assert abs(exp(1) - math.e) < 1e-9

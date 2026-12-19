"""Genesis wave 307: deg2rad."""

from __future__ import annotations

import math

from utils.world.deg2rad import deg2rad, rad2deg


def test_deg2rad():
    assert abs(deg2rad(180) - math.pi) < 1e-9
    assert abs(rad2deg(math.pi / 2) - 90) < 1e-9

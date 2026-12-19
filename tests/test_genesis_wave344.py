"""Genesis wave 344: degrees/radians aliases."""

from __future__ import annotations

import math

from utils.world.degrees import degrees, radians


def test_degrees_radians():
    assert abs(radians(180) - math.pi) < 1e-9
    assert abs(degrees(math.pi) - 180) < 1e-9

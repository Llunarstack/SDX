"""Genesis wave 423: log."""

from __future__ import annotations

import math

from utils.world.log import log


def test_log():
    assert abs(log(math.e) - 1.0) < 1e-9

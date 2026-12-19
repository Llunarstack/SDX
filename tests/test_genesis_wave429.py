"""Genesis wave 429: log2."""

from __future__ import annotations

from utils.world.log2 import log2


def test_log2():
    assert abs(log2(8) - 3.0) < 1e-9

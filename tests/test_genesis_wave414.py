"""Genesis wave 414: sqrt."""

from __future__ import annotations

from utils.world.sqrt import sqrt


def test_sqrt():
    assert abs(sqrt(9) - 3) < 1e-9

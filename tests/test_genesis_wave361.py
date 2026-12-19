"""Genesis wave 361: prod."""

from __future__ import annotations

from utils.world.prod import prod


def test_prod():
    assert abs(prod([2, 3, 4]) - 24) < 1e-9

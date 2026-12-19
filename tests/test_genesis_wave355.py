"""Genesis wave 355: avg."""

from __future__ import annotations

from utils.world.avg import avg


def test_avg():
    assert abs(avg([1, 2, 3, 4]) - 2.5) < 1e-9

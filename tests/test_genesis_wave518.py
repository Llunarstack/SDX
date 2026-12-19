"""Genesis wave 518: percent_of."""

from __future__ import annotations

from utils.world.percent_of import of_percent, percent_of


def test_percent_of():
    assert abs(percent_of(25, 200) - 12.5) < 1e-9
    assert abs(of_percent(50, 80) - 40.0) < 1e-9

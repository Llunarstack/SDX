"""Genesis wave 637: prev_power_of_two."""

from __future__ import annotations

from utils.world.prev_power_of_two import prev_power_of_two


def test_prev_power_of_two():
    assert prev_power_of_two(10) == 8
    assert prev_power_of_two(8) == 8

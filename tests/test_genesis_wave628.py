"""Genesis wave 628: next_power_of_two."""

from __future__ import annotations

from utils.world.next_power_of_two import next_power_of_two


def test_next_power_of_two():
    assert next_power_of_two(5) == 8
    assert next_power_of_two(8) == 8

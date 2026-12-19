"""Genesis wave 622: is_power_of_two."""

from __future__ import annotations

from utils.world.is_power_of_two import is_power_of_two


def test_is_power_of_two():
    assert is_power_of_two(8) is True
    assert is_power_of_two(7) is False

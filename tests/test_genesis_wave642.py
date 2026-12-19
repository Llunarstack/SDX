"""Genesis wave 642: bit_length."""

from __future__ import annotations

from utils.world.bit_length import bit_length


def test_bit_length():
    assert bit_length(8) == 4

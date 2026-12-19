"""Check if an integer is a power of two."""

from __future__ import annotations


def is_power_of_two(n: int) -> bool:
    v = int(n)
    return v > 0 and (v & (v - 1)) == 0

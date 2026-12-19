"""Next power of two >= n."""

from __future__ import annotations


def next_power_of_two(n: int) -> int:
    v = max(1, int(n))
    p = 1
    while p < v:
        p <<= 1
    return p

"""Previous power of two <= n (min 1)."""

from __future__ import annotations


def prev_power_of_two(n: int) -> int:
    v = max(1, int(n))
    p = 1
    while (p << 1) <= v:
        p <<= 1
    return p

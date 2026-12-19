"""Population count (number of set bits)."""

from __future__ import annotations


def popcount(n: int) -> int:
    return int(n).bit_count()

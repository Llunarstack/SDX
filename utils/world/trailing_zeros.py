"""Number of trailing zero bits."""

from __future__ import annotations


def trailing_zeros(n: int) -> int:
    v = int(n)
    if v == 0:
        return 0
    return (v & -v).bit_length() - 1

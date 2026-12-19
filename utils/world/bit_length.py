"""Bit length of an integer."""

from __future__ import annotations


def bit_length(n: int) -> int:
    return int(n).bit_length()

"""Integer clamp helper."""

from __future__ import annotations


def clamp_int(value: int, lo: int, hi: int) -> int:
    return max(int(lo), min(int(hi), int(value)))

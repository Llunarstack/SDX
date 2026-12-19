"""Next/prev power-of-two helpers for STFT sizes."""

from __future__ import annotations

import math


def next_pow2(n: int) -> int:
    if n <= 1:
        return 1
    return 1 << math.ceil(math.log2(n))


def prev_pow2(n: int) -> int:
    if n <= 1:
        return 1
    return 1 << math.floor(math.log2(n))

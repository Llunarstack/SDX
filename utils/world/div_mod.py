"""Integer divmod helper returning (q, r)."""

from __future__ import annotations


def div_mod(a: int, b: int) -> tuple[int, int]:
    return divmod(int(a), int(b))

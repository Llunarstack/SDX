"""Swap two token positions by index."""

from __future__ import annotations

from collections.abc import Sequence

from utils.prompt.strip_tokens import strip_tokens


def swap_tokens(parts: Sequence[str], i: int, j: int) -> list[str]:
    toks = strip_tokens(parts)
    n = len(toks)
    if not (0 <= i < n and 0 <= j < n):
        raise IndexError("token index out of range")
    toks[i], toks[j] = toks[j], toks[i]
    return toks

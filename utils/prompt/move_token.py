"""Move token from index i to index j."""

from __future__ import annotations

from collections.abc import Sequence

from utils.prompt.strip_tokens import strip_tokens


def move_token(parts: Sequence[str], i: int, j: int) -> list[str]:
    toks = strip_tokens(parts)
    n = len(toks)
    if not (0 <= i < n and 0 <= j < n):
        raise IndexError("token index out of range")
    item = toks.pop(i)
    toks.insert(j, item)
    return toks

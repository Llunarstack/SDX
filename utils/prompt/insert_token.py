"""Insert a token at index."""

from __future__ import annotations

from collections.abc import Sequence

from utils.prompt.strip_tokens import strip_tokens


def insert_token(parts: Sequence[str], index: int, token: str) -> list[str]:
    toks = strip_tokens(parts)
    t = str(token).strip()
    if not t:
        return toks
    if index < 0 or index > len(toks):
        raise IndexError("insert index out of range")
    return toks[:index] + [t] + toks[index:]

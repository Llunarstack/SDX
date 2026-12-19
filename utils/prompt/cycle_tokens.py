"""Rotate tokens left by k positions."""

from __future__ import annotations

from collections.abc import Sequence

from utils.prompt.strip_tokens import strip_tokens


def cycle_tokens(parts: Sequence[str], k: int = 1) -> list[str]:
    toks = strip_tokens(parts)
    if not toks:
        return []
    n = len(toks)
    kk = int(k) % n
    return toks[kk:] + toks[:kk]

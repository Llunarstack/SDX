"""Shortest token (lexicographic tie-break)."""

from __future__ import annotations

from collections.abc import Sequence

from utils.prompt.strip_tokens import strip_tokens


def shortest_token(parts: Sequence[str]) -> str:
    toks = strip_tokens(parts)
    if not toks:
        return ""
    return min(toks, key=lambda t: (len(t), t))

"""Longest token (lexicographic tie-break)."""

from __future__ import annotations

from collections.abc import Sequence

from utils.prompt.strip_tokens import strip_tokens


def longest_token(parts: Sequence[str]) -> str:
    toks = strip_tokens(parts)
    if not toks:
        return ""
    return max(toks, key=lambda t: (len(t), t))

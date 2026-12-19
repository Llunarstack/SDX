"""Token at index or empty string."""

from __future__ import annotations

from collections.abc import Sequence

from utils.prompt.strip_tokens import strip_tokens


def token_at(parts: Sequence[str], index: int) -> str:
    toks = strip_tokens(parts)
    if index < 0 or index >= len(toks):
        return ""
    return toks[index]

"""First index of token or -1."""

from __future__ import annotations

from collections.abc import Sequence

from utils.prompt.strip_tokens import strip_tokens


def find_token(parts: Sequence[str], token: str) -> int:
    t = str(token).strip()
    toks = strip_tokens(parts)
    try:
        return toks.index(t)
    except ValueError:
        return -1

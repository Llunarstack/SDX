"""Max token length."""

from __future__ import annotations

from collections.abc import Sequence

from utils.prompt.strip_tokens import strip_tokens


def max_token_len(parts: Sequence[str]) -> int:
    toks = strip_tokens(parts)
    return max((len(t) for t in toks), default=0)

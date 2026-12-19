"""Average token length."""

from __future__ import annotations

from collections.abc import Sequence

from utils.prompt.strip_tokens import strip_tokens


def avg_token_len(parts: Sequence[str]) -> float:
    toks = strip_tokens(parts)
    if not toks:
        return 0.0
    return sum(len(t) for t in toks) / float(len(toks))

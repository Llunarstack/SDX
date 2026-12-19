"""True if a tokenssubseteq b."""

from __future__ import annotations

from collections.abc import Sequence

from utils.prompt.token_set import token_set


def tokens_issubset(a: Sequence[str], b: Sequence[str]) -> bool:
    return token_set(a).issubset(token_set(b))

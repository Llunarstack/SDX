"""True if a tokensuperseteq b."""

from __future__ import annotations

from collections.abc import Sequence

from utils.prompt.token_set import token_set


def tokens_issuperset(a: Sequence[str], b: Sequence[str]) -> bool:
    return token_set(a).issuperset(token_set(b))

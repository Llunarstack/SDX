"""Tokens in a but not b."""

from __future__ import annotations

from collections.abc import Sequence

from utils.prompt.token_set import token_set


def tokens_diff(a: Sequence[str], b: Sequence[str]) -> set[str]:
    return token_set(a) - token_set(b)

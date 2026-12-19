"""True if stripped token sequences match."""

from __future__ import annotations

from collections.abc import Sequence

from utils.prompt.strip_tokens import strip_tokens


def tokens_equal(a: Sequence[str], b: Sequence[str]) -> bool:
    return strip_tokens(a) == strip_tokens(b)

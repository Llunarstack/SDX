"""Sort tokens by length then lexicographically."""

from __future__ import annotations

from collections.abc import Sequence

from utils.prompt.strip_tokens import strip_tokens


def sort_tokens_by_len(parts: Sequence[str]) -> list[str]:
    return sorted(strip_tokens(parts), key=lambda t: (len(t), t))

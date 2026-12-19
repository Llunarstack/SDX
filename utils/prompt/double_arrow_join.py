"""Join tokens with ' <=> '."""

from __future__ import annotations

from collections.abc import Sequence

from utils.prompt.strip_tokens import strip_tokens


def double_arrow_join(parts: Sequence[str]) -> str:
    return " <=> ".join(strip_tokens(parts))

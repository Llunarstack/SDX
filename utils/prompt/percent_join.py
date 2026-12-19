"""Join tokens with percent signs."""

from __future__ import annotations

from collections.abc import Sequence

from utils.prompt.strip_tokens import strip_tokens


def percent_join(parts: Sequence[str]) -> str:
    return "%".join(strip_tokens(parts))

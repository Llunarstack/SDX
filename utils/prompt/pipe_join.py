"""Join tokens with pipes."""

from __future__ import annotations

from collections.abc import Sequence

from utils.prompt.strip_tokens import strip_tokens


def pipe_join(parts: Sequence[str]) -> str:
    return "|".join(strip_tokens(parts))

"""Join tokens with underscores."""

from __future__ import annotations

from collections.abc import Sequence

from utils.prompt.strip_tokens import strip_tokens


def snake_join(parts: Sequence[str]) -> str:
    return "_".join(strip_tokens(parts))

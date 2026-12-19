"""Sort tokens alphabetically."""

from __future__ import annotations

from collections.abc import Sequence

from utils.prompt.strip_tokens import strip_tokens


def sort_tokens(parts: Sequence[str]) -> list[str]:
    return sorted(strip_tokens(parts))

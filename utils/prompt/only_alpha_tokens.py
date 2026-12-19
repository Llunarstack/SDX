"""Keep tokens that are alphabetic only."""

from __future__ import annotations

from collections.abc import Sequence

from utils.prompt.strip_tokens import strip_tokens


def only_alpha_tokens(parts: Sequence[str]) -> list[str]:
    return [t for t in strip_tokens(parts) if t.isalpha()]

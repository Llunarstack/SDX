"""Slice tokens [start:end]."""

from __future__ import annotations

from collections.abc import Sequence

from utils.prompt.strip_tokens import strip_tokens


def slice_tokens(parts: Sequence[str], start: int = 0, end: int | None = None) -> list[str]:
    return strip_tokens(parts)[start:end]

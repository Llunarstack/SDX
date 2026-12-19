"""Title-case tokens."""

from __future__ import annotations

from collections.abc import Sequence


def title_tokens(parts: Sequence[str]) -> list[str]:
    return [str(p).strip().title() for p in parts if str(p).strip()]

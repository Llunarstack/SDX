"""Map a function over tokens."""

from __future__ import annotations

from collections.abc import Callable, Sequence


def map_tokens(parts: Sequence[str], fn: Callable[[str], str]) -> list[str]:
    return [fn(str(p).strip()) for p in parts if str(p).strip()]

"""Keep tokens matching a predicate."""

from __future__ import annotations

from collections.abc import Callable, Sequence


def filter_tokens(parts: Sequence[str], pred: Callable[[str], bool]) -> list[str]:
    return [str(p).strip() for p in parts if str(p).strip() and pred(str(p).strip())]

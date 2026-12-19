"""Statistical mode (most common value) for hashable items."""

from __future__ import annotations

from collections import Counter
from collections.abc import Hashable, Iterable
from typing import TypeVar

T = TypeVar("T", bound=Hashable)


def mode(values: Iterable[T]) -> T:
    counts = Counter(values)
    if not counts:
        raise ValueError("mode() arg is an empty sequence")
    return counts.most_common(1)[0][0]

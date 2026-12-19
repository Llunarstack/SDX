"""True if both predicates pass."""

from __future__ import annotations

from collections.abc import Callable
from typing import TypeVar

T = TypeVar("T")


def both(p: Callable[[T], bool], q: Callable[[T], bool]) -> Callable[[T], bool]:
    def _fn(x: T) -> bool:
        return bool(p(x)) and bool(q(x))

    return _fn

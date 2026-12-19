"""Negate a predicate."""

from __future__ import annotations

from collections.abc import Callable
from typing import TypeVar

T = TypeVar("T")


def not_pred(p: Callable[[T], bool]) -> Callable[[T], bool]:
    def _fn(x: T) -> bool:
        return not bool(p(x))

    return _fn
